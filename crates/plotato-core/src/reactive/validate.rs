//! Structural and semantic validation for [`InteractiveSpec`].

use std::collections::{HashMap, HashSet};

use crate::CoreError;
use crate::patch::parse_json_pointer;
use crate::spec::{
    AxesProjection, AxesSpec, ControlBinding, ControlSpec, InteractiveSpec, KeyframeTrackSpec,
    PatchTemplateOp, PatchTemplateValue,
};

pub(crate) fn validate_interactive_spec(
    inter: &InteractiveSpec,
    valid_axes_ids: &HashSet<usize>,
    axes: &[AxesSpec],
) -> Result<(), CoreError> {
    let mut axes_map: HashMap<usize, &AxesSpec> = HashMap::with_capacity(valid_axes_ids.len());
    fn index_axes<'a>(ax: &'a AxesSpec, map: &mut HashMap<usize, &'a AxesSpec>) {
        map.insert(ax.id, ax);
        if let Some(ref tx) = ax.twin_x {
            index_axes(tx, map);
        }
        if let Some(ref ty) = ax.twin_y {
            index_axes(ty, map);
        }
        for twin in &ax.extra_twins {
            index_axes(twin, map);
        }
        for panel in &ax.panels {
            index_axes(&panel.axes, map);
        }
        for inset in &ax.insets {
            index_axes(&inset.axes, map);
        }
    }
    for ax in axes {
        index_axes(ax, &mut axes_map);
    }

    let mut track_ids = HashSet::with_capacity(inter.keyframes.len());
    for track in &inter.keyframes {
        validate_id("keyframe track", &track.id, &mut track_ids)?;
        validate_keyframe_track(track, valid_axes_ids, &axes_map)?;
    }

    let mut control_ids = HashSet::with_capacity(inter.controls.len());
    for ctrl in &inter.controls {
        validate_id("control", ctrl.id(), &mut control_ids)?;
        validate_control(ctrl, &track_ids, valid_axes_ids, &axes_map)?;
    }

    let mut axis_link_ids = HashSet::with_capacity(inter.axis_links.len());
    for link in &inter.axis_links {
        validate_id("axis_link", &link.id, &mut axis_link_ids)?;
        let distinct = validate_link_axes("axis_link", &link.id, &link.axes_ids, valid_axes_ids)?;
        if distinct < 2 {
            return Err(CoreError::InvalidSpec(format!(
                "axis_link {:?} must reference at least 2 distinct axes",
                link.id
            )));
        }
    }

    let mut cam_link_ids = HashSet::with_capacity(inter.camera_links.len());
    for link in &inter.camera_links {
        validate_id("camera_link", &link.id, &mut cam_link_ids)?;
        let distinct = validate_link_axes("camera_link", &link.id, &link.axes_ids, valid_axes_ids)?;
        if distinct < 2 {
            return Err(CoreError::InvalidSpec(format!(
                "camera_link {:?} must reference at least 2 distinct axes",
                link.id
            )));
        }
        for &aid in &link.axes_ids {
            if let Some(ax) = axes_map.get(&aid)
                && !is_3d_projection(&ax.projection)
            {
                return Err(CoreError::InvalidSpec(format!(
                    "camera_link {:?} references non-3D axes id {aid}",
                    link.id
                )));
            }
        }
    }

    let mut brush_ids = HashSet::with_capacity(inter.brushes.len());
    for brush in &inter.brushes {
        validate_id("brush", &brush.id, &mut brush_ids)?;
        if !brush.unselected_alpha.is_finite() || !(0.0..=1.0).contains(&brush.unselected_alpha) {
            return Err(CoreError::InvalidSpec(format!(
                "brush {:?} unselected_alpha must be finite in [0.0, 1.0], got {}",
                brush.id, brush.unselected_alpha
            )));
        }
        if brush.modes.is_empty() {
            return Err(CoreError::InvalidSpec(format!(
                "brush {:?} modes must not be empty",
                brush.id
            )));
        }
        if !brush.modes.contains(&brush.default_mode) {
            return Err(CoreError::InvalidSpec(format!(
                "brush {:?} default_mode {:?} is not in modes {:?}",
                brush.id, brush.default_mode, brush.modes
            )));
        }
        for &aid in &brush.axes_ids {
            if !valid_axes_ids.contains(&aid) {
                return Err(CoreError::InvalidSpec(format!(
                    "brush {:?} references unknown axes id {aid}",
                    brush.id
                )));
            }
        }
    }

    Ok(())
}

fn validate_control(
    ctrl: &ControlSpec,
    track_ids: &HashSet<String>,
    valid_axes_ids: &HashSet<usize>,
    axes_map: &HashMap<usize, &AxesSpec>,
) -> Result<(), CoreError> {
    match ctrl {
        ControlSpec::Slider {
            id,
            min,
            max,
            step,
            value,
            play,
            bindings,
            ..
        } => {
            if !min.is_finite() || !max.is_finite() || max <= min {
                return Err(CoreError::InvalidSpec(format!(
                    "slider {id:?} requires finite min < max, got ({min}, {max})"
                )));
            }
            if !step.is_finite() || *step <= 0.0 {
                return Err(CoreError::InvalidSpec(format!(
                    "slider {id:?} requires finite step > 0, got {step}"
                )));
            }
            if !value.is_finite() || *value < *min || *value > *max {
                return Err(CoreError::InvalidSpec(format!(
                    "slider {id:?} value {value} must be finite and within [{min}, {max}]"
                )));
            }
            if let Some(p) = play
                && (!p.fps.is_finite() || p.fps <= 0.0 || p.fps > 120.0)
            {
                return Err(CoreError::InvalidSpec(format!(
                    "slider {id:?} playback fps must be finite in (0.0, 120.0], got {}",
                    p.fps
                )));
            }
            for b in bindings {
                validate_binding(b, id, track_ids, valid_axes_ids, axes_map)?;
            }
        }
        ControlSpec::Toggle { id, bindings, .. } => {
            for b in bindings {
                validate_binding(b, id, track_ids, valid_axes_ids, axes_map)?;
            }
        }
        ControlSpec::Dropdown {
            id,
            options,
            selected,
            bindings,
            ..
        } => {
            if options.is_empty() {
                return Err(CoreError::InvalidSpec(format!(
                    "dropdown {id:?} options must not be empty"
                )));
            }
            let mut seen = HashSet::with_capacity(options.len());
            for opt in options {
                if opt.value.trim().is_empty() {
                    return Err(CoreError::InvalidSpec(format!(
                        "dropdown {id:?} option value must not be empty"
                    )));
                }
                if !seen.insert(opt.value.as_str()) {
                    return Err(CoreError::InvalidSpec(format!(
                        "dropdown {id:?} has duplicate option value {:?}",
                        opt.value
                    )));
                }
            }
            if !seen.contains(selected.as_str()) {
                return Err(CoreError::InvalidSpec(format!(
                    "dropdown {id:?} selected value {selected:?} does not match any option"
                )));
            }
            for b in bindings {
                validate_binding(b, id, track_ids, valid_axes_ids, axes_map)?;
            }
        }
        ControlSpec::Custom {
            id,
            plugin_kind,
            bindings,
            ..
        } => {
            if plugin_kind.trim().is_empty() {
                return Err(CoreError::InvalidSpec(format!(
                    "custom control {id:?} plugin_kind must not be empty"
                )));
            }
            for b in bindings {
                validate_binding(b, id, track_ids, valid_axes_ids, axes_map)?;
            }
        }
    }
    Ok(())
}

fn validate_binding(
    binding: &ControlBinding,
    control_id: &str,
    track_ids: &HashSet<String>,
    valid_axes_ids: &HashSet<usize>,
    axes_map: &HashMap<usize, &AxesSpec>,
) -> Result<(), CoreError> {
    match binding {
        ControlBinding::JsonPatchTemplate { ops, .. } => {
            if ops.is_empty() {
                return Err(CoreError::InvalidSpec(format!(
                    "control {control_id:?} json_patch_template must contain at least one op"
                )));
            }
            for op in ops {
                validate_patch_op(op, control_id)?;
            }
        }
        ControlBinding::KeyframeTrack { track_id, .. } => {
            if !track_ids.contains(track_id) {
                return Err(CoreError::InvalidSpec(format!(
                    "control {control_id:?} references unknown keyframe track {track_id:?}"
                )));
            }
        }
        ControlBinding::SeriesVisibility {
            axes_id,
            series_indices,
            ..
        } => {
            let ax = axes_map.get(axes_id).ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "control {control_id:?} series_visibility references unknown axes id {axes_id}"
                ))
            })?;
            for &si in series_indices {
                if si >= ax.series.len() {
                    return Err(CoreError::InvalidSpec(format!(
                        "control {control_id:?} series_visibility index {si} out of range for axes {axes_id} (len {})",
                        ax.series.len()
                    )));
                }
            }
        }
        ControlBinding::AxisScale { axes_id, .. } => {
            if !valid_axes_ids.contains(axes_id) {
                return Err(CoreError::InvalidSpec(format!(
                    "control {control_id:?} axis_scale references unknown axes id {axes_id}"
                )));
            }
        }
        ControlBinding::GridVisibility { axes_ids } => {
            for &aid in axes_ids {
                if !valid_axes_ids.contains(&aid) {
                    return Err(CoreError::InvalidSpec(format!(
                        "control {control_id:?} grid_visibility references unknown axes id {aid}"
                    )));
                }
            }
        }
        ControlBinding::CameraPreset { axes_id, presets } => {
            let ax = axes_map.get(axes_id).ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "control {control_id:?} camera_preset references unknown axes id {axes_id}"
                ))
            })?;
            if !is_3d_projection(&ax.projection) {
                return Err(CoreError::InvalidSpec(format!(
                    "control {control_id:?} camera_preset targets non-3D axes id {axes_id}"
                )));
            }
            if presets.is_empty() {
                return Err(CoreError::InvalidSpec(format!(
                    "control {control_id:?} camera_preset presets must not be empty"
                )));
            }
        }
        ControlBinding::SliceIndex {
            axes_id,
            series_index,
            pointer,
        } => {
            let ax = axes_map.get(axes_id).ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "control {control_id:?} slice_index references unknown axes id {axes_id}"
                ))
            })?;
            if *series_index >= ax.series.len() {
                return Err(CoreError::InvalidSpec(format!(
                    "control {control_id:?} slice_index series_index {series_index} out of range for axes {axes_id}"
                )));
            }
            if !pointer.starts_with('/') {
                return Err(CoreError::InvalidSpec(format!(
                    "control {control_id:?} slice_index pointer {pointer:?} must start with '/'"
                )));
            }
            parse_json_pointer(pointer)?;
        }
    }
    Ok(())
}

fn validate_patch_op(op: &PatchTemplateOp, control_id: &str) -> Result<(), CoreError> {
    match op.op.as_str() {
        "replace" | "add" => {
            if op.value.is_none() {
                return Err(CoreError::InvalidSpec(format!(
                    "control {control_id:?} patch op {:?} requires a value",
                    op.op
                )));
            }
        }
        "remove" => {}
        other => {
            return Err(CoreError::InvalidSpec(format!(
                "control {control_id:?} unsupported patch template op {other:?} (expected 'replace', 'add', or 'remove')"
            )));
        }
    }

    let probe_path = op.path.replace("{index}", "0");
    let tokens = parse_json_pointer(&probe_path)?;
    if let Some(root) = tokens.first().map(String::as_str)
        && matches!(root, "spec_version" | "schema_version" | "interactive")
    {
        return Err(CoreError::InvalidSpec(format!(
            "control {control_id:?} patch template path {:?} cannot mutate '/{root}'",
            op.path
        )));
    }

    if let Some(PatchTemplateValue::Affine {
        scale,
        offset,
        clamp_min,
        clamp_max,
    }) = &op.value
    {
        if !scale.is_finite() || !offset.is_finite() {
            return Err(CoreError::InvalidSpec(format!(
                "control {control_id:?} affine patch value requires finite scale and offset"
            )));
        }
        if let Some(lo) = clamp_min
            && !lo.is_finite()
        {
            return Err(CoreError::InvalidSpec(format!(
                "control {control_id:?} affine clamp_min must be finite"
            )));
        }
        if let Some(hi) = clamp_max
            && !hi.is_finite()
        {
            return Err(CoreError::InvalidSpec(format!(
                "control {control_id:?} affine clamp_max must be finite"
            )));
        }
        if let (Some(lo), Some(hi)) = (clamp_min, clamp_max)
            && lo > hi
        {
            return Err(CoreError::InvalidSpec(format!(
                "control {control_id:?} affine clamp_min ({lo}) > clamp_max ({hi})"
            )));
        }
    }
    Ok(())
}

fn validate_keyframe_track(
    track: &KeyframeTrackSpec,
    valid_axes_ids: &HashSet<usize>,
    axes_map: &HashMap<usize, &AxesSpec>,
) -> Result<(), CoreError> {
    if track.frames.is_empty() {
        return Err(CoreError::InvalidSpec(format!(
            "keyframe track {:?} must contain at least one frame",
            track.id
        )));
    }
    let mut prev_at: Option<f64> = None;
    for (idx, frame) in track.frames.iter().enumerate() {
        if !frame.at.is_finite() {
            return Err(CoreError::InvalidSpec(format!(
                "keyframe track {:?} frame {idx} has non-finite `at`: {}",
                track.id, frame.at
            )));
        }
        if let Some(prev) = prev_at
            && frame.at <= prev
        {
            return Err(CoreError::InvalidSpec(format!(
                "keyframe track {:?} frames must have strictly increasing `at` ({prev} >= {})",
                track.id, frame.at
            )));
        }
        prev_at = Some(frame.at);

        for sd in &frame.series_deltas {
            let ax = axes_map.get(&sd.axes_id).ok_or_else(|| {
                CoreError::InvalidSpec(format!(
                    "keyframe track {:?} frame {idx} references unknown axes id {}",
                    track.id, sd.axes_id
                ))
            })?;
            if sd.series_index >= ax.series.len() {
                return Err(CoreError::InvalidSpec(format!(
                    "keyframe track {:?} frame {idx} series_index {} out of range for axes {}",
                    track.id, sd.series_index, sd.axes_id
                )));
            }
            if let Some(a) = sd.alpha
                && (!a.is_finite() || !(0.0..=1.0).contains(&a))
            {
                return Err(CoreError::InvalidSpec(format!(
                    "keyframe track {:?} frame {idx} series alpha {a} must be finite in [0.0, 1.0]",
                    track.id
                )));
            }
        }

        for ad in &frame.axes_deltas {
            if !valid_axes_ids.contains(&ad.axes_id) {
                return Err(CoreError::InvalidSpec(format!(
                    "keyframe track {:?} frame {idx} axes_delta references unknown axes id {}",
                    track.id, ad.axes_id
                )));
            }
            if let Some((lo, hi)) = ad.xlim
                && (!lo.is_finite() || !hi.is_finite() || lo == hi)
            {
                return Err(CoreError::InvalidSpec(format!(
                    "keyframe track {:?} frame {idx} has invalid xlim ({lo}, {hi})",
                    track.id
                )));
            }
            if let Some((lo, hi)) = ad.ylim
                && (!lo.is_finite() || !hi.is_finite() || lo == hi)
            {
                return Err(CoreError::InvalidSpec(format!(
                    "keyframe track {:?} frame {idx} has invalid ylim ({lo}, {hi})",
                    track.id
                )));
            }
        }
    }
    Ok(())
}

fn validate_id(kind: &str, id: &str, seen: &mut HashSet<String>) -> Result<(), CoreError> {
    if id.trim().is_empty() {
        return Err(CoreError::InvalidSpec(format!(
            "interactive {kind} id must not be empty"
        )));
    }
    if !seen.insert(id.to_string()) {
        return Err(CoreError::InvalidSpec(format!(
            "duplicate interactive {kind} id {id:?}"
        )));
    }
    Ok(())
}

fn validate_link_axes(
    kind: &str,
    id: &str,
    axes_ids: &[usize],
    valid_axes_ids: &HashSet<usize>,
) -> Result<usize, CoreError> {
    let mut distinct = HashSet::with_capacity(axes_ids.len());
    for &aid in axes_ids {
        if !valid_axes_ids.contains(&aid) {
            return Err(CoreError::InvalidSpec(format!(
                "{kind} {id:?} references unknown axes id {aid}"
            )));
        }
        distinct.insert(aid);
    }
    Ok(distinct.len())
}

fn is_3d_projection(proj: &AxesProjection) -> bool {
    matches!(
        proj,
        AxesProjection::ThreeD(_) | AxesProjection::Globe3D { .. }
    )
}
