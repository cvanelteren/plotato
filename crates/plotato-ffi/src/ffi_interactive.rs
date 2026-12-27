//! C99 FFI bindings for Plotato's declarative `InteractiveSpec` controls, links,
//! selection brushes, and precomputed keyframe tracks.

use plotato_core::{
    AxisLinkSpec, BrushMode, CameraLinkSpec, ControlBinding, ControlSpec, DropdownOption,
    InteractiveSpec, LoopMode, PlaybackSpec, SelectionBrushSpec,
};

use crate::prelude::*;
use crate::*;

fn parse_bindings_json(raw: Option<String>) -> Result<Vec<ControlBinding>, String> {
    let Some(s) = raw else {
        return Ok(Vec::new());
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    InteractiveSpec::bindings_from_json(trimmed).map_err(|e| format!("invalid bindings_json: {e}"))
}

fn parse_dropdown_options_json(raw: &str) -> Result<Vec<DropdownOption>, String> {
    InteractiveSpec::dropdown_options_from_json(raw)
        .map_err(|e| format!("invalid options_json: {e}"))
}

unsafe fn copy_u32_axes_ids(
    axes_ids: *const u32,
    n_axes: usize,
    name: &str,
) -> Result<Vec<usize>, String> {
    if n_axes == 0 {
        return Ok(Vec::new());
    }
    if axes_ids.is_null() {
        return Err(format!("null pointer for `{name}` with length {n_axes}"));
    }
    if n_axes > 65_536 {
        return Err(format!("`{name}` length {n_axes} exceeds maximum (65536)"));
    }
    let mut out = Vec::with_capacity(n_axes);
    for i in 0..n_axes {
        let v = unsafe { ptr::read_unaligned(axes_ids.add(i)) };
        out.push(v as usize);
    }
    Ok(out)
}

/// Add a declarative slider control to `fig`'s `InteractiveSpec`.
///
/// Pass `play_fps <= 0.0` or `NaN` to disable playback transport.
/// Pass `bindings_json = NULL` or `""` for no bindings, or a JSON array of `ControlBinding`.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// `fig` must be a valid handle returned by `plotato_figure_new` (or null, which returns `-1`).
/// Non-null string pointers must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn plotato_add_slider(
    fig: *mut PlotatoFigure,
    id: *const c_char,
    label: *const c_char,
    min: f64,
    max: f64,
    step: f64,
    value: f64,
    play_fps: f64,
    bindings_json: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let id = unsafe { cstr_nonempty(id, "id") }?
            .ok_or_else(|| "slider `id` must be non-empty".to_string())?;
        let label = unsafe { cstr_nonempty(label, "label") }?.unwrap_or_else(|| id.clone());
        let bindings =
            parse_bindings_json(unsafe { cstr_nonempty(bindings_json, "bindings_json") }?)?;
        let play = if play_fps.is_finite() && play_fps > 0.0 {
            Some(PlaybackSpec {
                fps: play_fps,
                loop_mode: LoopMode::Loop,
                autoplay: false,
            })
        } else {
            None
        };

        let mut candidate = fig.spec.clone();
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
                unit: None,
                format: None,
                play,
                bindings,
                throttle_ms: 33,
                host_callback: false,
            });
        candidate.validate().map_err(|e| e.to_string())?;
        fig.spec = candidate;
        Ok(())
    })
}

/// Add a declarative boolean toggle control to `fig`'s `InteractiveSpec`.
///
/// `value` is nonzero for `true`, `0` for `false`.
/// Pass `bindings_json = NULL` or `""` for no bindings, or a JSON array of `ControlBinding`.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// `fig` must be a valid figure handle and non-null string pointers must be NUL-terminated UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_toggle(
    fig: *mut PlotatoFigure,
    id: *const c_char,
    label: *const c_char,
    value: i32,
    bindings_json: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let id = unsafe { cstr_nonempty(id, "id") }?
            .ok_or_else(|| "toggle `id` must be non-empty".to_string())?;
        let label = unsafe { cstr_nonempty(label, "label") }?.unwrap_or_else(|| id.clone());
        let bindings =
            parse_bindings_json(unsafe { cstr_nonempty(bindings_json, "bindings_json") }?)?;

        let mut candidate = fig.spec.clone();
        candidate
            .interactive_mut()
            .controls
            .push(ControlSpec::Toggle {
                id,
                label,
                value: value != 0,
                bindings,
                host_callback: false,
            });
        candidate.validate().map_err(|e| e.to_string())?;
        fig.spec = candidate;
        Ok(())
    })
}

/// Add a declarative dropdown selector control to `fig`'s `InteractiveSpec`.
///
/// `options_json` is a JSON array of strings (`["Iso", "Top"]`) or `{"value","label"}` objects.
/// Pass `selected = NULL` or `""` to default to the first option's value.
/// Pass `bindings_json = NULL` or `""` for no bindings.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// `fig` must be a valid figure handle and non-null string pointers must be NUL-terminated UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_dropdown(
    fig: *mut PlotatoFigure,
    id: *const c_char,
    label: *const c_char,
    options_json: *const c_char,
    selected: *const c_char,
    bindings_json: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let id = unsafe { cstr_nonempty(id, "id") }?
            .ok_or_else(|| "dropdown `id` must be non-empty".to_string())?;
        let label = unsafe { cstr_nonempty(label, "label") }?.unwrap_or_else(|| id.clone());
        let opt_str = unsafe { cstr_nonempty(options_json, "options_json") }?
            .ok_or_else(|| "dropdown `options_json` must be non-empty".to_string())?;
        let options = parse_dropdown_options_json(&opt_str)?;
        let selected = match unsafe { cstr_nonempty(selected, "selected") }? {
            Some(s) => s,
            None => options.first().map(|o| o.value.clone()).unwrap_or_default(),
        };
        let bindings =
            parse_bindings_json(unsafe { cstr_nonempty(bindings_json, "bindings_json") }?)?;

        let mut candidate = fig.spec.clone();
        candidate
            .interactive_mut()
            .controls
            .push(ControlSpec::Dropdown {
                id,
                label,
                options,
                selected,
                bindings,
                host_callback: false,
            });
        candidate.validate().map_err(|e| e.to_string())?;
        fig.spec = candidate;
        Ok(())
    })
}

/// Register a precomputed `KeyframeTrackSpec` from UTF-8 JSON on `fig`.
///
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// `fig` must be a valid figure handle and `track_json` must be a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_keyframes(
    fig: *mut PlotatoFigure,
    track_json: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let raw = unsafe { cstr_nonempty(track_json, "track_json") }?
            .ok_or_else(|| "`track_json` must be non-empty".to_string())?;
        let track = InteractiveSpec::keyframe_track_from_json(&raw)
            .map_err(|e| format!("invalid track_json: {e}"))?;
        let mut candidate = fig.spec.clone();
        candidate.interactive_mut().keyframes.push(track);
        candidate.validate().map_err(|e| e.to_string())?;
        fig.spec = candidate;
        Ok(())
    })
}

/// Link interactive 2D pan/zoom across `axes_ids[0..n_axes]`.
///
/// Pass `id = NULL` or `""` to auto-generate a unique link group id.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// `fig` must be a valid figure handle and `axes_ids` must point to `n_axes` readable `u32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_link_axes(
    fig: *mut PlotatoFigure,
    id: *const c_char,
    axes_ids: *const u32,
    n_axes: usize,
    link_x: i32,
    link_y: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let ids = unsafe { copy_u32_axes_ids(axes_ids, n_axes, "axes_ids") }?;
        let mut candidate = fig.spec.clone();
        let link_id = match unsafe { cstr_nonempty(id, "id") }? {
            Some(s) => s,
            None => format!(
                "axis_link_{}",
                candidate
                    .interactive
                    .as_ref()
                    .map_or(0, |i| i.axis_links.len())
            ),
        };
        candidate.interactive_mut().axis_links.push(AxisLinkSpec {
            id: link_id,
            axes_ids: ids,
            link_x: link_x != 0,
            link_y: link_y != 0,
        });
        candidate.validate().map_err(|e| e.to_string())?;
        fig.spec = candidate;
        Ok(())
    })
}

/// Link interactive 3D / Globe3D camera orbits across `axes_ids[0..n_axes]`.
///
/// Pass `id = NULL` or `""` to auto-generate a unique camera link group id.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// `fig` must be a valid figure handle and `axes_ids` must point to `n_axes` readable `u32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_link_cameras(
    fig: *mut PlotatoFigure,
    id: *const c_char,
    axes_ids: *const u32,
    n_axes: usize,
    sync_distance: i32,
    sync_fov: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let ids = unsafe { copy_u32_axes_ids(axes_ids, n_axes, "axes_ids") }?;
        let mut candidate = fig.spec.clone();
        let link_id = match unsafe { cstr_nonempty(id, "id") }? {
            Some(s) => s,
            None => format!(
                "camera_link_{}",
                candidate
                    .interactive
                    .as_ref()
                    .map_or(0, |i| i.camera_links.len())
            ),
        };
        candidate
            .interactive_mut()
            .camera_links
            .push(CameraLinkSpec {
                id: link_id,
                axes_ids: ids,
                sync_distance: sync_distance != 0,
                sync_fov: sync_fov != 0,
            });
        candidate.validate().map_err(|e| e.to_string())?;
        fig.spec = candidate;
        Ok(())
    })
}

/// Attach a declarative box/lasso selection brush to `fig`.
///
/// Pass `axes_ids = NULL, n_axes = 0` to apply across all 2D/Geo/WCS subplots.
/// `default_mode` accepts `"box"` or `"lasso"` (`NULL`/empty defaults to `"box"`).
/// Pass `unselected_alpha < 0.0` or `NaN` for the default (`0.20`).
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// `fig` must be a valid figure handle and when `n_axes > 0`, `axes_ids` must point to `n_axes` readable `u32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_enable_brush(
    fig: *mut PlotatoFigure,
    id: *const c_char,
    axes_ids: *const u32,
    n_axes: usize,
    default_mode: *const c_char,
    linked: i32,
    unselected_alpha: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let ids = unsafe { copy_u32_axes_ids(axes_ids, n_axes, "axes_ids") }?;
        let mode = match unsafe { cstr_nonempty(default_mode, "default_mode") }?
            .as_deref()
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            None | Some("box") => BrushMode::Box,
            Some("lasso") => BrushMode::Lasso,
            Some(other) => {
                return Err(format!(
                    "invalid brush mode {other:?}; expected 'box' or 'lasso'"
                ));
            }
        };
        let alpha = if unselected_alpha.is_finite() && unselected_alpha >= 0.0 {
            unselected_alpha as f32
        } else {
            0.20
        };
        let mut candidate = fig.spec.clone();
        let brush_id = match unsafe { cstr_nonempty(id, "id") }? {
            Some(s) => s,
            None => format!(
                "brush_{}",
                candidate
                    .interactive
                    .as_ref()
                    .map_or(0, |i| i.brushes.len())
            ),
        };
        candidate
            .interactive_mut()
            .brushes
            .push(SelectionBrushSpec {
                id: brush_id,
                axes_ids: ids,
                modes: vec![BrushMode::Box, BrushMode::Lasso],
                default_mode: mode,
                linked: linked != 0,
                unselected_alpha: alpha,
                highlight_color: None,
                host_callback: false,
            });
        candidate.validate().map_err(|e| e.to_string())?;
        fig.spec = candidate;
        Ok(())
    })
}

/// Set or replace `fig`'s full `InteractiveSpec` from UTF-8 JSON.
///
/// Pass `interactive_json = NULL`, `""`, or `"null"` to clear interactivity.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// `fig` must be a valid figure handle and non-null `interactive_json` must be NUL-terminated UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_interactive_json(
    fig: *mut PlotatoFigure,
    interactive_json: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let raw = unsafe { cstr_nonempty(interactive_json, "interactive_json") }?;
        let mut candidate = fig.spec.clone();
        match raw.as_deref().map(str::trim) {
            None | Some("") | Some("null") => {
                candidate.interactive = None;
            }
            Some(json) => {
                let parsed = InteractiveSpec::from_json(json)
                    .map_err(|e| format!("invalid interactive_json: {e}"))?;
                candidate.interactive = Some(parsed);
            }
        }
        candidate.validate().map_err(|e| e.to_string())?;
        fig.spec = candidate;
        Ok(())
    })
}

/// Serialize `fig`'s `InteractiveSpec` to UTF-8 JSON (or `"null"` when none is attached).
///
/// Always release the returned buffer with `plotato_free_buffer()`.
///
/// # Safety
/// `fig` must be a valid figure handle returned by `plotato_figure_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_get_interactive_json(fig: *const PlotatoFigure) -> PlotatoBuffer {
    run_buffer(|| {
        let fig = unsafe { with_fig(fig) }?;
        let json =
            InteractiveSpec::option_to_json(&fig.spec.interactive).map_err(|e| e.to_string())?;
        Ok(PlotatoBuffer::from_utf8_string(json))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(s: &str) -> CString {
        CString::new(s).expect("CString")
    }

    #[test]
    fn ffi_interactive_lifecycle_and_validation() {
        unsafe {
            let fig = plotato_figure_new(1, 2, 6.0, 3.2, 96.0);
            assert!(!fig.is_null());

            let x = [0.0, 1.0, 2.0];
            let y = [1.0, 2.0, 1.5];
            assert_eq!(
                plotato_add_line(
                    fig,
                    0,
                    x.as_ptr(),
                    y.as_ptr(),
                    3,
                    ptr::null(),
                    ptr::null(),
                    1.5
                ),
                0
            );
            assert_eq!(
                plotato_add_scatter(
                    fig,
                    1,
                    x.as_ptr(),
                    y.as_ptr(),
                    3,
                    20.0,
                    ptr::null(),
                    ptr::null()
                ),
                0
            );

            let svg_before = plotato_render_svg(fig);
            let before_bytes = slice::from_raw_parts(svg_before.ptr, svg_before.len).to_vec();
            plotato_free_buffer(svg_before);

            let initial = plotato_get_interactive_json(fig);
            let initial_str =
                std::str::from_utf8(slice::from_raw_parts(initial.ptr, initial.len)).unwrap();
            assert_eq!(initial_str, "null");
            plotato_free_buffer(initial);

            let id_t = c("t");
            let lbl_t = c("Time");
            assert_eq!(
                plotato_add_slider(
                    fig,
                    id_t.as_ptr(),
                    lbl_t.as_ptr(),
                    0.0,
                    10.0,
                    0.5,
                    2.0,
                    24.0,
                    ptr::null()
                ),
                0
            );

            let id_g = c("grid");
            let lbl_g = c("Grid");
            let bind_g = c(r#"[{"kind":"grid_visibility","axes_ids":[0,1]}]"#);
            assert_eq!(
                plotato_add_toggle(fig, id_g.as_ptr(), lbl_g.as_ptr(), 1, bind_g.as_ptr()),
                0
            );

            let id_m = c("mode");
            let opts_m = c(r#"["fast","exact"]"#);
            let sel_m = c("fast");
            assert_eq!(
                plotato_add_dropdown(
                    fig,
                    id_m.as_ptr(),
                    id_m.as_ptr(),
                    opts_m.as_ptr(),
                    sel_m.as_ptr(),
                    ptr::null()
                ),
                0
            );

            let track = c(
                r#"{"id":"sim","frames":[{"at":0.0,"series_deltas":[{"axes_id":0,"series_index":0,"y":[1.0,2.0,1.5]}]},{"at":10.0,"series_deltas":[{"axes_id":0,"series_index":0,"y":[2.0,3.0,2.5]}]}]}"#,
            );
            assert_eq!(plotato_add_keyframes(fig, track.as_ptr()), 0);

            let axes_pair = [0u32, 1u32];
            assert_eq!(
                plotato_link_axes(fig, ptr::null(), axes_pair.as_ptr(), 2, 1, 0),
                0
            );

            let lasso = c("lasso");
            assert_eq!(
                plotato_enable_brush(fig, ptr::null(), ptr::null(), 0, lasso.as_ptr(), 1, 0.25),
                0
            );

            // Linking 3D cameras on 2D axes fails cleanly without corrupting state
            assert_eq!(
                plotato_link_cameras(fig, ptr::null(), axes_pair.as_ptr(), 2, 1, 0),
                -1
            );
            assert!(!plotato_last_error().is_null());

            let got = plotato_get_interactive_json(fig);
            let got_str = std::str::from_utf8(slice::from_raw_parts(got.ptr, got.len)).unwrap();
            assert!(got_str.contains("\"t\""));
            assert!(got_str.contains("\"sim\""));
            assert!(got_str.contains("\"lasso\""));
            plotato_free_buffer(got);

            // Static SVG export must stay byte-for-byte identical
            let svg_after = plotato_render_svg(fig);
            let after_bytes = slice::from_raw_parts(svg_after.ptr, svg_after.len).to_vec();
            plotato_free_buffer(svg_after);
            assert_eq!(after_bytes, before_bytes);

            // Clearing via set_interactive_json(NULL) restores "null"
            assert_eq!(plotato_set_interactive_json(fig, ptr::null()), 0);
            let cleared = plotato_get_interactive_json(fig);
            let cleared_str =
                std::str::from_utf8(slice::from_raw_parts(cleared.ptr, cleared.len)).unwrap();
            assert_eq!(cleared_str, "null");
            plotato_free_buffer(cleared);

            plotato_figure_free(fig);
        }
    }
}
