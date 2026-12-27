//! C99 FFI bindings for Plotato's zero-allocation ring-buffer streaming telemetry engine.

use crate::prelude::*;
use crate::*;

/// Register a fixed-capacity single-channel streaming telemetry line on subplot `ax_idx`.
///
/// Pass `window_width <= 0.0` or `NaN` to disable fixed sliding-window clipping.
/// Pass `label = NULL` / `color = NULL` / `downsample = NULL` for defaults.
/// Pass `linewidth <= 0.0` or `NaN` for theme default line width, and `max_points = 0`
/// for the default downsampling budget (`2048`).
///
/// Returns a non-zero `stream_id` on success, or `0` on error (check `plotato_last_error()`).
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`label`, `color`, `downsample`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_stream_line(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    capacity: usize,
    window_width: f64,
    label: *const c_char,
    color: *const c_char,
    linewidth: f64,
    downsample: *const c_char,
    max_points: usize,
) -> u64 {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<u64, String> {
        let fig = unsafe { with_fig_mut(fig) }?;
        let window = if window_width.is_finite() && window_width > 0.0 {
            Some(window_width)
        } else {
            None
        };
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let ds_str = unsafe { cstr_nonempty(downsample, "downsample") }?;

        let method = match ds_str.as_deref() {
            Some(name) => DownsampleMethod::from_name(name).map_err(|e| e.to_string())?,
            None => DownsampleMethod::MinMax,
        };
        let budget = if max_points == 0 {
            DEFAULT_STREAM_MAX_POINTS
        } else {
            max_points
        };
        let parsed_color = parse_stream_color(&fig.spec, ax_idx as usize, col_str.as_deref())
            .map_err(|e| e.to_string())?;

        let mut cfg = StreamConfig::single(capacity, window).with_downsample(method, budget);
        if let Some(l) = lbl {
            cfg = cfg.with_label(l);
        }
        if let Some(c) = parsed_color {
            cfg = cfg.with_color(c);
        }
        if linewidth.is_finite() && linewidth > 0.0 {
            cfg = cfg.with_linewidth(linewidth);
        }

        fig.streams
            .register_stream(&mut fig.spec, ax_idx as usize, cfg)
            .map_err(|e| e.to_string())
    }));

    match res {
        Ok(Ok(id)) => id,
        Ok(Err(err)) => {
            set_last_error(err);
            0
        }
        Err(payload) => {
            set_last_error(panic_payload_to_string(payload));
            0
        }
    }
}

/// Push a single `(x, y)` sample into `stream_id` with zero heap allocation.
///
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_stream_push(
    fig: *mut PlotatoFigure,
    stream_id: u64,
    x: f64,
    y: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        fig.streams.push(stream_id, x, y).map_err(|e| e.to_string())
    })
}

/// Push `n` `(xs[i], ys[i])` samples into `stream_id` using zero-copy slice access when aligned.
///
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null input slice pointer (`xs`, `ys`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_stream_push_batch(
    fig: *mut PlotatoFigure,
    stream_id: u64,
    xs: *const f64,
    ys: *const f64,
    n: usize,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if n == 0 {
            return Ok(());
        }
        if xs.is_null() {
            return Err(format!("null pointer for `xs` with length {n}"));
        }
        if ys.is_null() {
            return Err(format!("null pointer for `ys` with length {n}"));
        }
        if n > MAX_F64_SLICE_LEN {
            return Err(format!(
                "length {n} for stream batch exceeds maximum ({MAX_F64_SLICE_LEN})"
            ));
        }
        if xs.is_aligned() && ys.is_aligned() {
            let x_slice = unsafe { slice::from_raw_parts(xs, n) };
            let y_slice = unsafe { slice::from_raw_parts(ys, n) };
            fig.streams
                .push_batch(stream_id, x_slice, y_slice)
                .map_err(|e| e.to_string())
        } else {
            let x_vec = unsafe { copy_f64_slice(xs, n, "xs") }?;
            let y_vec = unsafe { copy_f64_slice(ys, n, "ys") }?;
            fig.streams
                .push_batch(stream_id, &x_vec, &y_vec)
                .map_err(|e| e.to_string())
        }
    })
}

/// Clear all buffered telemetry samples for `stream_id` while retaining ring-buffer capacity.
///
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_stream_clear(fig: *mut PlotatoFigure, stream_id: u64) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        fig.streams
            .clear_stream(stream_id)
            .map_err(|e| e.to_string())
    })
}

/// Sync all dirty streams into `fig`'s scene graph in-place.
///
/// Pass `target_points = 0` to use each stream's configured downsampling budget.
/// Returns `1` if any axes bounds changed (layout dirty), `0` if synced without layout
/// change (or nothing dirty), or `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_stream_sync(fig: *mut PlotatoFigure, target_points: usize) -> i32 {
    run_count(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let budget = (target_points > 0).then_some(target_points);
        let report = fig
            .streams
            .sync_into_spec(&mut fig.spec, budget)
            .map_err(|e| e.to_string())?;
        Ok(i32::from(report.layout_dirty))
    })
}

/// Sync all dirty streams into `fig` and return a UTF-8 JSON `StreamDeltaBatch` payload
/// suitable for live desktop viewers and browser embed telemetry (`__plotatoApplyStreamDelta`).
///
/// Pass `target_points = 0` to use each stream's configured downsampling budget.
/// Release the returned buffer with `plotato_free_buffer`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_stream_frame_delta_json(
    fig: *mut PlotatoFigure,
    target_points: usize,
) -> PlotatoBuffer {
    run_buffer(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let budget = (target_points > 0).then_some(target_points);
        let batch = fig
            .streams
            .take_frame_deltas(&mut fig.spec, budget)
            .map_err(|e| e.to_string())?;
        let json = batch.to_json().map_err(|e| e.to_string())?;
        Ok(PlotatoBuffer::from_utf8_string(json))
    })
}
