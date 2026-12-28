//! FFI lifecycle, figure/axes configuration, formatting, annotations, legends, and colorbars.

use crate::prelude::*;
use crate::*;

/// Return a NUL-terminated UTF-8 string describing the most recent error on the current
/// thread, or `NULL` if the previous call succeeded.
///
/// The returned pointer is borrowed from thread-local storage and remains valid until the
/// next Plotato FFI call on the same thread.
#[unsafe(no_mangle)]
pub extern "C" fn plotato_last_error() -> *const c_char {
    match catch_unwind(|| {
        LAST_ERROR.with(|slot| match slot.borrow().as_ref() {
            Some(cstr) => cstr.as_ptr(),
            None => ptr::null(),
        })
    }) {
        Ok(p) => p,
        Err(_) => ptr::null(),
    }
}

/// Create a new `nrows x ncols` figure handle.
///
/// Pass `width_in <= 0.0` and `height_in <= 0.0` for automatic UltraPlot sizing.
/// Pass `dpi == 0.0` to use the default DPI (`150.0`).
/// Returns `NULL` on invalid arguments; inspect [`plotato_last_error`] for details.
#[unsafe(no_mangle)]
pub extern "C" fn plotato_figure_new(
    nrows: u32,
    ncols: u32,
    width_in: f64,
    height_in: f64,
    dpi: f64,
) -> *mut PlotatoFigure {
    run_ptr(|| {
        if nrows == 0 || ncols == 0 {
            return Err(format!("nrows ({nrows}) and ncols ({ncols}) must be >= 1"));
        }
        let total_subplots = nrows
            .checked_mul(ncols)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("subplot count overflow: {nrows}x{ncols}"))?;
        if total_subplots > MAX_SUBPLOTS {
            return Err(format!(
                "subplot count {nrows}x{ncols} ({total_subplots}) exceeds maximum allowed ({MAX_SUBPLOTS})"
            ));
        }
        if !width_in.is_finite() || !height_in.is_finite() {
            return Err(format!(
                "width_in ({width_in}) and height_in ({height_in}) must be finite"
            ));
        }
        if !dpi.is_finite() || dpi < 0.0 {
            return Err(format!("invalid dpi: {dpi}"));
        }

        let mut spec = FigureSpec::subplots(nrows as usize, ncols as usize);
        if width_in > 0.0 && height_in > 0.0 {
            spec = spec.with_size_in(width_in, height_in);
        } else if width_in > 0.0 || height_in > 0.0 {
            return Err(format!(
                "width_in ({width_in}) and height_in ({height_in}) must both be positive or both <= 0 for auto-sizing"
            ));
        }
        if dpi > 0.0 {
            spec = spec.with_dpi(dpi);
        }
        spec.validate().map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(PlotatoFigure::from_spec(spec))))
    })
}

/// Deserialize a figure from a NUL-terminated UTF-8 JSON string matching [`FigureSpec`].
///
/// Returns `NULL` on error.
///
/// # Safety
/// - Any non-null C string pointer (`json_utf8`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_figure_from_json(json_utf8: *const c_char) -> *mut PlotatoFigure {
    run_ptr(|| {
        if json_utf8.is_null() {
            return Err("json_utf8 pointer is null".to_string());
        }
        let s = unsafe { CStr::from_ptr(json_utf8) }
            .to_str()
            .map_err(|e| format!("invalid UTF-8 in json_utf8: {e}"))?;
        let spec = FigureSpec::from_json(s).map_err(|e| format!("JSON parse error: {e}"))?;
        spec.validate().map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(PlotatoFigure::from_spec(spec))))
    })
}

/// Serialize a figure to pretty-printed UTF-8 JSON.
///
/// Free the returned buffer with [`plotato_free_buffer`].
///
/// # Safety
/// - `fig` must be a valid handle returned by `plotato_figure_new` (or null, in which case an error is reported).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_figure_to_json(fig: *const PlotatoFigure) -> PlotatoBuffer {
    run_buffer(|| {
        let fig = unsafe { with_fig(fig) }?;
        let json = fig
            .spec
            .to_json()
            .map_err(|e| format!("JSON serialize error: {e}"))?;
        Ok(PlotatoBuffer::from_utf8_string(json))
    })
}

/// Atomically apply an RFC 6902 JSON Patch string to a figure in place.
///
/// If any operation fails or the resulting `FigureSpec` fails schema/invariant
/// validation, `fig` is left completely untouched and `-1` is returned with an
/// error diagnostic stored in [`plotato_last_error`].
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`patch_json`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_figure_apply_patch(
    fig: *mut PlotatoFigure,
    patch_json: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if patch_json.is_null() {
            return Err("patch_json pointer is null".to_string());
        }
        let patch_str = unsafe { CStr::from_ptr(patch_json) }
            .to_str()
            .map_err(|e| format!("invalid UTF-8 in patch_json: {e}"))?;
        fig.spec.apply_patch(patch_str).map_err(|e| e.to_string())
    })
}

/// Free a [`PlotatoFigure`] previously created by [`plotato_figure_new`] or
/// [`plotato_figure_from_json`]. Passing `NULL` is a safe no-op.
///
/// # Safety
/// - `fig` must be null or a live handle returned by `plotato_figure_new` (or a composition constructor) and must not be freed more than once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_figure_free(fig: *mut PlotatoFigure) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !fig.is_null() {
            unsafe {
                drop(Box::from_raw(fig));
            }
        }
    }));
}

/// Set the figure theme by name (`"light"`, `"dark"`, `"paper"`, `"presentation"`,
/// `"ultraplot"`, `"publication"`, `"nature"`, `"nature_minimal"`, etc.).
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`theme_name`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_theme(
    fig: *mut PlotatoFigure,
    theme_name: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let name = unsafe { cstr_nonempty(theme_name, "theme_name") }?
            .ok_or_else(|| "theme_name must be non-empty".to_string())?;
        let theme = parse_theme_name(&name)?;
        fig.spec.grid.inner_pad_pt = theme.inner_pad_em * theme.font_size;
        fig.spec.grid.outer_pad_pt = theme.outer_pad_em * theme.font_size;
        fig.spec.theme = theme;
        Ok(())
    })
}

/// Set or clear the figure-level super-title (`NULL` or `""` clears it).
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`suptitle`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_figure_set_suptitle(
    fig: *mut PlotatoFigure,
    suptitle: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let title = unsafe { cstr_nonempty(suptitle, "suptitle") }?;
        fig.spec.suptitle = title;
        Ok(())
    })
}

/// Set subplot horizontal (`wspace_pt`) and vertical (`hspace_pt`) spacing in points.
/// Negative or `NaN` leaves the corresponding spacing unchanged.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_figure_set_spacing(
    fig: *mut PlotatoFigure,
    wspace_pt: f64,
    hspace_pt: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if wspace_pt.is_infinite() || hspace_pt.is_infinite() {
            return Err(format!(
                "spacing must be finite or NaN, got wspace_pt={wspace_pt}, hspace_pt={hspace_pt}"
            ));
        }
        if !wspace_pt.is_nan() && wspace_pt >= 0.0 {
            fig.spec.grid.wspace_pt = Some(wspace_pt);
        }
        if !hspace_pt.is_nan() && hspace_pt >= 0.0 {
            fig.spec.grid.hspace_pt = Some(hspace_pt);
        }
        Ok(())
    })
}

/// Set explicit x and/or y axis data limits on subplot `ax_idx`.
/// Passing `NaN` for any bound leaves that bound unchanged.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_axes_limits(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    xmin: f64,
    xmax: f64,
    ymin: f64,
    ymax: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if xmin.is_infinite() || xmax.is_infinite() || ymin.is_infinite() || ymax.is_infinite() {
            return Err("axes limits must be finite or NaN".to_string());
        }
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;

        let resolve_pair = |lo: f64,
                            hi: f64,
                            existing: Option<(f64, f64)>,
                            data_fallback: Option<(f64, f64)>,
                            axis_name: &str|
         -> Result<Option<(f64, f64)>, String> {
            match (lo.is_nan(), hi.is_nan()) {
                (true, true) => Ok(None),
                (false, false) => Ok(Some((lo, hi))),
                _ => {
                    let (base_lo, base_hi) = existing.or(data_fallback).ok_or_else(|| {
                        format!(
                            "cannot set single {axis_name} bound without existing {axis_name}lim or plotted data"
                        )
                    })?;
                    Ok(Some((
                        if lo.is_nan() { base_lo } else { lo },
                        if hi.is_nan() { base_hi } else { hi },
                    )))
                }
            }
        };

        let need_data = (xmin.is_nan() != xmax.is_nan() && ax.config.xlim.is_none())
            || (ymin.is_nan() != ymax.is_nan() && ax.config.ylim.is_none());
        let (dx, dy) = if need_data {
            axes_data_bounds(ax)
        } else {
            (None, None)
        };

        let new_x = resolve_pair(xmin, xmax, ax.config.xlim, dx, "x")?;
        let new_y = resolve_pair(ymin, ymax, ax.config.ylim, dy, "y")?;
        if let Some(lim) = new_x {
            ax.config.xlim = Some(lim);
        }
        if let Some(lim) = new_y {
            ax.config.ylim = Some(lim);
        }
        Ok(())
    })
}

/// Set Tufte-style x and/or y spine clipping bounds on subplot `ax_idx` without
/// altering data limits. Passing `NaN` for any bound leaves that bound unchanged.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_axes_spine_bounds(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    xlo: f64,
    xhi: f64,
    ylo: f64,
    yhi: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if xlo.is_infinite() || xhi.is_infinite() || ylo.is_infinite() || yhi.is_infinite() {
            return Err("axes spine bounds must be finite or NaN".to_string());
        }
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;

        let resolve_pair = |lo: f64,
                            hi: f64,
                            existing: Option<(f64, f64)>,
                            lim_fallback: Option<(f64, f64)>,
                            data_fallback: Option<(f64, f64)>,
                            axis_name: &str|
         -> Result<Option<(f64, f64)>, String> {
            match (lo.is_nan(), hi.is_nan()) {
                (true, true) => Ok(None),
                (false, false) => Ok(Some((lo, hi))),
                _ => {
                    let (base_lo, base_hi) = existing
                        .or(lim_fallback)
                        .or(data_fallback)
                        .ok_or_else(|| {
                            format!(
                                "cannot set single {axis_name} spine bound without existing spine bounds, {axis_name}lim, or plotted data"
                            )
                        })?;
                    Ok(Some((
                        if lo.is_nan() { base_lo } else { lo },
                        if hi.is_nan() { base_hi } else { hi },
                    )))
                }
            }
        };

        let existing_x = ax.config.x_bounds;
        let existing_y = ax.config.y_bounds;
        let need_data = (xlo.is_nan() != xhi.is_nan()
            && existing_x.is_none()
            && ax.config.xlim.is_none())
            || (ylo.is_nan() != yhi.is_nan() && existing_y.is_none() && ax.config.ylim.is_none());
        let (dx, dy) = if need_data {
            axes_data_bounds(ax)
        } else {
            (None, None)
        };

        let new_x = resolve_pair(xlo, xhi, existing_x, ax.config.xlim, dx, "x")?;
        let new_y = resolve_pair(ylo, yhi, existing_y, ax.config.ylim, dy, "y")?;
        if let Some(sb) = new_x {
            ax.config.x_bounds = Some(sb);
        }
        if let Some(sb) = new_y {
            ax.config.y_bounds = Some(sb);
        }
        Ok(())
    })
}

/// Enable (`inbounds != 0`) or disable (`inbounds == 0`) 1D in-bounds auto-scaling
/// on subplot `ax_idx`. Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_axes_inbounds(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    inbounds: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        ax.config.inbounds = inbounds != 0;
        Ok(())
    })
}

/// Register a single font file (`.ttf`, `.otf`, `.ttc`) at runtime across all backends.
/// Returns the number of newly registered fonts (`>= 0`) or `-1` on error.
///
/// # Safety
/// - Any non-null C string pointer (`path`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_register_font_file(path: *const c_char) -> i32 {
    run_count(|| {
        let path_str = unsafe { cstr_nonempty(path, "path") }?
            .ok_or_else(|| "font path must not be null or empty".to_string())?;
        let count = plotato_style::register_font_file(&path_str).map_err(|e| e.to_string())?;
        Ok(i32::try_from(count).unwrap_or(i32::MAX))
    })
}

/// Recursively scan `dir` and register all `.ttf`, `.otf`, and `.ttc` font files at runtime.
/// Returns the number of newly registered font files (`>= 0`) or `-1` on error.
///
/// # Safety
/// - Any non-null C string pointer (`dir`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_register_font_dir(dir: *const c_char) -> i32 {
    run_count(|| {
        let dir_str = unsafe { cstr_nonempty(dir, "dir") }?
            .ok_or_else(|| "font directory must not be null or empty".to_string())?;
        let count = plotato_style::register_font_dir(&dir_str).map_err(|e| e.to_string())?;
        Ok(i32::try_from(count).unwrap_or(i32::MAX))
    })
}

/// Set the x and/or y axis scale on subplot `ax_idx` (`"linear"`, `"log"`, `"symlog"`,
/// `"asinh"`, `"logicle"`, `"datetime"`, etc.). Passing `NULL` or `""` leaves the corresponding scale unchanged.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`xscale`, `yscale`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_axes_scale(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    xscale: *const c_char,
    yscale: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let xs = unsafe { cstr_nonempty(xscale, "xscale") }?
            .map(|s| parse_scale_name(&s))
            .transpose()?;
        let ys = unsafe { cstr_nonempty(yscale, "yscale") }?
            .map(|s| parse_scale_name(&s))
            .transpose()?;

        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        if let Some(s) = xs {
            ax.config.xscale = s;
        }
        if let Some(s) = ys {
            ax.config.yscale = s;
        }
        Ok(())
    })
}

/// Enable (`visible != 0`) or disable (`visible == 0`) major gridlines on subplot `ax_idx`.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_axes_grid(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    visible: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let vis = visible != 0;
        ax.config.grid_x = Some(vis);
        ax.config.grid_y = Some(vis);
        Ok(())
    })
}

/// Configure a `DateTime` tick formatter on subplot `ax_idx` (`axis`: `0` = x, `1` = y).
///
/// `fmt` may be `NULL` or `""` for adaptive concise formatting.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`fmt`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_axes_date_format(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    axis: i32,
    fmt: *const c_char,
    tz_offset_secs: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if axis != 0 && axis != 1 {
            return Err(format!("axis must be 0 (x) or 1 (y), got {axis}"));
        }
        let fmt_opt = unsafe { cstr_nonempty(fmt, "fmt") }?;
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let spec = FormatterSpec::DateTime {
            format: fmt_opt,
            tz_offset_secs,
        };
        if axis == 0 {
            ax.config.x_formatter = Some(spec);
        } else {
            ax.config.y_formatter = Some(spec);
        }
        Ok(())
    })
}

/// Add a text annotation at data coordinates `(x, y)` on subplot `ax_idx`.
///
/// Pass `fontsize <= 0.0` for theme default font size; `color` may be `NULL` or empty.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`text`, `color`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_annotation(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    text: *const c_char,
    x: f64,
    y: f64,
    fontsize: f64,
    color: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !x.is_finite() || !y.is_finite() {
            return Err(format!(
                "annotation coordinates must be finite, got ({x}, {y})"
            ));
        }
        if !fontsize.is_finite() {
            return Err(format!(
                "annotation fontsize must be finite, got {fontsize}"
            ));
        }
        let text_str = unsafe { cstr_optional(text, "text") }?
            .ok_or_else(|| "text pointer is null".to_string())?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let resolved_color = match col_str.as_deref() {
            Some(c) => {
                let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                Some(parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?)
            }
            None => None,
        };
        ax.annotations.push(AnnotationSpec {
            text: text_str,
            x,
            y,
            color: resolved_color,
            font_size: (fontsize > 0.0).then_some(fontsize),
            align: TextAlign::Left,
            valign: Default::default(),
            font_weight: Default::default(),
            linespacing: None,
            in_axes_fraction: false,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: None,
            bbox_pad: 0.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
            italic: false,
            clip_on: None,
            font_family: None,
        });
        Ok(())
    })
}

/// Set optional `title`, `xlabel`, and `ylabel` on subplot `ax_idx`.
///
/// Passing `NULL` leaves the corresponding field unchanged; passing an empty string `""`
/// clears it. Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`title`, `xlabel`, `ylabel`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_format_axes(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    title: *const c_char,
    xlabel: *const c_char,
    ylabel: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let title_opt = unsafe { cstr_optional(title, "title") }?;
        let xlabel_opt = unsafe { cstr_optional(xlabel, "xlabel") }?;
        let ylabel_opt = unsafe { cstr_optional(ylabel, "ylabel") }?;

        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        if let Some(t) = title_opt {
            ax.config.title = if t.is_empty() { None } else { Some(t) };
        }
        if let Some(xl) = xlabel_opt {
            ax.config.xlabel = if xl.is_empty() { None } else { Some(xl) };
        }
        if let Some(yl) = ylabel_opt {
            ax.config.ylabel = if yl.is_empty() { None } else { Some(yl) };
        }
        Ok(())
    })
}

/// Add an automatic legend for subplot `ax_idx` at location `loc` (e.g. `"ur"`,
/// `"upper left"`, `"outer bottom"`). Passing `NULL` or empty defaults to `"upper right"`.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`loc`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_legend(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    loc: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if fig.spec.axes_ref(ax_idx as usize).is_none() {
            return Err(format!("unknown axes index {ax_idx}"));
        }
        let parsed_loc = match unsafe { cstr_nonempty(loc, "loc") }? {
            Some(s) => parse_legend_location(&s)?,
            None => LegendLocation::UpperRight,
        };
        fig.spec
            .add_legend(GuideTarget::Axes(ax_idx as usize), parsed_loc, None, None);
        Ok(())
    })
}

/// Add a colorbar attached to subplot `ax_idx` on `side` (`"right"`, `"left"`, `"top"`,
/// `"bottom"` or `"r"`, `"l"`, `"t"`, `"b"`).
///
/// `side` and `cmap` may be `NULL`/empty for defaults (`"right"` and theme sequential cmap).
/// `label` may be `NULL` or empty. Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`side`, `cmap`, `label`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_colorbar(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    side: *const c_char,
    cmap: *const c_char,
    vmin: f64,
    vmax: f64,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if fig.spec.axes_ref(ax_idx as usize).is_none() {
            return Err(format!("unknown axes index {ax_idx}"));
        }
        if !vmin.is_finite() || !vmax.is_finite() {
            return Err(format!(
                "colorbar vmin ({vmin}) and vmax ({vmax}) must be finite"
            ));
        }
        let parsed_side = match unsafe { cstr_nonempty(side, "side") }? {
            Some(s) => parse_side(&s)?,
            None => Side::Right,
        };
        let theme = fig.spec.effective_theme();
        let cmap_name = match unsafe { cstr_nonempty(cmap, "cmap") }? {
            Some(s) => s,
            None => theme.cmap_sequential.clone(),
        };
        fig.spec
            .validate_colormap(&cmap_name)
            .map_err(|e| e.to_string())?;
        let lbl = unsafe { cstr_nonempty(label, "label") }?;

        fig.spec.add_colorbar(
            GuideTarget::Axes(ax_idx as usize),
            parsed_side,
            cmap_name,
            vmin,
            vmax,
            lbl.as_deref(),
        );
        Ok(())
    })
}

/// Add a mappable-synced colorbar attached to subplot `ax_idx`.
///
/// Pass `series_idx < 0` to pick the last colormapped series on `ax_idx`, or a 0-based
/// index into `ax.series`. Automatically derives `colormap`, `vmin`, `vmax`, and contour `extend`.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`side`, `label`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_series_colorbar(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    series_idx: i32,
    side: *const c_char,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let parsed_side = match unsafe { cstr_nonempty(side, "side") }? {
            Some(s) => parse_side(&s)?,
            None => Side::Right,
        };
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_ref(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;

        let (cmap_name, vmin, vmax, extend) = if series_idx < 0 {
            ax.series
                .iter()
                .rev()
                .find_map(|s| extract_series_mappable(s, &theme.cmap_sequential))
                .ok_or_else(|| format!("no colormapped series found on axes {ax_idx}"))?
        } else {
            let idx = series_idx as usize;
            let series = ax.series.get(idx).ok_or_else(|| {
                format!(
                    "series index {idx} out of bounds for axes {ax_idx} (len {})",
                    ax.series.len()
                )
            })?;
            extract_series_mappable(series, &theme.cmap_sequential)
                .ok_or_else(|| format!("series {idx} on axes {ax_idx} is not colormapped"))?
        };

        if !vmin.is_finite() || !vmax.is_finite() {
            return Err(format!(
                "derived colorbar vmin ({vmin}) and vmax ({vmax}) must be finite"
            ));
        }
        fig.spec
            .validate_colormap(&cmap_name)
            .map_err(|e| e.to_string())?;

        fig.spec.add_colorbar(
            GuideTarget::Axes(ax_idx as usize),
            parsed_side,
            cmap_name,
            vmin,
            vmax,
            lbl.as_deref(),
        );
        if extend != ColorbarExtend::Neither
            && let Some(GuideSpec::Colorbar { extend: cb_ext, .. }) = fig.spec.guides.last_mut()
        {
            *cb_ext = extend;
        }
        Ok(())
    })
}
