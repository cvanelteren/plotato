//! FFI core 1D/2D series, ternary diagrams, cards, and statistical distributions.

use crate::prelude::*;
use crate::*;

/// Resolve an optional color string against subplot `ax_idx` (or advance the theme color cycle)
/// without cloning the full [`Theme`] when no `theme_override` is set.
fn resolve_axes_color(
    spec: &FigureSpec,
    ax_idx: u32,
    col_str: Option<&str>,
) -> Result<Color, String> {
    let theme = spec.effective_theme_cow();
    let ax = spec
        .axes_ref(ax_idx as usize)
        .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
    match col_str {
        Some(c) => {
            let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
            parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())
        }
        None => Ok(ax.next_cycle_color(&theme)),
    }
}

/// Add a 2D line series to subplot `ax_idx`.
///
/// `label` and `color` may be `NULL` or empty for defaults. Pass `linewidth <= 0.0` to use
/// the theme default line width. Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`label`, `color`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`x`, `y`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_line(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    n: usize,
    label: *const c_char,
    color: *const c_char,
    linewidth: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !linewidth.is_finite() {
            return Err(format!("linewidth must be finite, got {linewidth}"));
        }
        let col_str = unsafe { cstr_nonempty_ref(color, "color") }?;
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let resolved_color = resolve_axes_color(&fig.spec, ax_idx, col_str)?;
        let (lw, marker_size) = {
            let theme = fig.spec.effective_theme_cow();
            let lw = if linewidth > 0.0 {
                linewidth
            } else {
                theme.line_width
            };
            (lw, theme.marker_size)
        };
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let ys = unsafe { copy_f64_slice(y, n, "y") }?;
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Line {
            x: xs,
            y: ys,
            label: lbl,
            color: resolved_color,
            linewidth: lw,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: marker_size,
            alpha: 1.0,
            step: StepMode::None,
            zorder,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        Ok(())
    })
}

/// Add a 2D line series with optional [`PlotatoLineOpts`] styling to subplot `ax_idx`.
///
/// `opts` may be `NULL` for defaults. Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`label`, `color`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`x`, `y`, `opts`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_line_styled(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    n: usize,
    label: *const c_char,
    color: *const c_char,
    linewidth: f64,
    opts: *const PlotatoLineOpts,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !linewidth.is_finite() {
            return Err(format!("linewidth must be finite, got {linewidth}"));
        }
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let ys = unsafe { copy_f64_slice(y, n, "y") }?;
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let col_str = unsafe { cstr_nonempty_ref(color, "color") }?;

        let (linestyle, marker, alpha, step) =
            if let Some(o) = unsafe { opts.as_ref() } {
                let ls = match unsafe { cstr_nonempty_ref(o.linestyle, "linestyle") }? {
                    Some(s) => LineStyle::from_str_spec(s)
                        .ok_or_else(|| format!("unknown linestyle: {s}"))?,
                    None => LineStyle::Solid,
                };
                let mk = match unsafe { cstr_nonempty_ref(o.marker, "marker") }? {
                    Some(s) => MarkerShape::from_str_spec(s)
                        .ok_or_else(|| format!("unknown marker: {s}"))?,
                    None => MarkerShape::None,
                };
                let a = parse_opt_alpha(o.alpha, 1.0)?;
                let st = match unsafe { cstr_nonempty_ref(o.step, "step") }? {
                    Some(s) => parse_step_mode(s)?,
                    None => StepMode::None,
                };
                (ls, mk, a, st)
            } else {
                (LineStyle::Solid, MarkerShape::None, 1.0, StepMode::None)
            };

        let resolved_color = resolve_axes_color(&fig.spec, ax_idx, col_str)?;
        let (lw, marker_size) = {
            let theme = fig.spec.effective_theme_cow();
            let lw = if linewidth > 0.0 {
                linewidth
            } else {
                theme.line_width
            };
            (lw, theme.marker_size)
        };
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Line {
            x: xs,
            y: ys,
            label: lbl,
            color: resolved_color,
            linewidth: lw,
            linestyle,
            marker,
            markersize: marker_size,
            alpha,
            step,
            zorder,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        Ok(())
    })
}

/// Add a 2D scatter series to subplot `ax_idx`.
///
/// `size` is marker area in `pt^2` (pass `<= 0.0` for theme default). `label` and `color`
/// may be `NULL` or empty. Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`label`, `color`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`x`, `y`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_scatter(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    n: usize,
    size: f64,
    label: *const c_char,
    color: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !size.is_finite() {
            return Err(format!("scatter size must be finite, got {size}"));
        }
        let col_str = unsafe { cstr_nonempty_ref(color, "color") }?;
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let resolved_color = resolve_axes_color(&fig.spec, ax_idx, col_str)?;
        let (area, edgewidth) = {
            let theme = fig.spec.effective_theme_cow();
            let area = if size > 0.0 {
                size
            } else {
                theme.marker_size * theme.marker_size
            };
            (area, theme.patch_linewidth)
        };
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let ys = unsafe { copy_f64_slice(y, n, "y") }?;
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Scatter {
            x: xs,
            y: ys,
            sizes: vec![area],
            color: resolved_color,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth,
            alpha: 1.0,
            label: lbl,
            zorder,
            source_len: None,
            source_indices: None,
        });
        Ok(())
    })
}

/// Add a 2D scatter series with optional [`PlotatoScatterOpts`] styling to subplot `ax_idx`.
///
/// `opts` may be `NULL` for defaults. Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`label`, `color`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`x`, `y`, `opts`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_scatter_styled(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    n: usize,
    size: f64,
    label: *const c_char,
    color: *const c_char,
    opts: *const PlotatoScatterOpts,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !size.is_finite() {
            return Err(format!("scatter size must be finite, got {size}"));
        }
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let ys = unsafe { copy_f64_slice(y, n, "y") }?;
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let theme = fig.spec.effective_theme();
        let (marker, alpha, c_values, colormap) = if let Some(o) = unsafe { opts.as_ref() } {
            let mk = match unsafe { cstr_nonempty(o.marker, "marker") }? {
                Some(s) => {
                    MarkerShape::from_str_spec(&s).ok_or_else(|| format!("unknown marker: {s}"))?
                }
                None => MarkerShape::Circle,
            };
            let a = parse_opt_alpha(o.alpha, 1.0)?;
            let cv = if o.c_values.is_null() {
                None
            } else {
                Some(unsafe { copy_f64_slice(o.c_values, n, "c_values") }?)
            };
            let cmap_opt = match unsafe { cstr_nonempty(o.cmap, "cmap") }? {
                Some(name) => {
                    fig.spec
                        .validate_colormap(&name)
                        .map_err(|e| e.to_string())?;
                    Some(name)
                }
                None => cv.as_ref().map(|_| theme.cmap_sequential.clone()),
            };
            (mk, a, cv, cmap_opt)
        } else {
            (MarkerShape::Circle, 1.0, None, None)
        };

        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let resolved_color = match col_str.as_deref() {
            Some(c) => {
                let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?
            }
            None => ax.next_cycle_color(&theme),
        };
        let area = if size > 0.0 {
            size
        } else {
            theme.marker_size * theme.marker_size
        };
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Scatter {
            x: xs,
            y: ys,
            sizes: vec![area],
            color: resolved_color,
            c_values,
            colormap,
            vmin: None,
            vmax: None,
            marker,
            edgecolor: None,
            edgewidth: theme.patch_linewidth,
            alpha,
            label: lbl,
            zorder,
            source_len: None,
            source_indices: None,
        });
        Ok(())
    })
}

/// Add a vertical bar series to subplot `ax_idx`.
///
/// Pass `width <= 0.0` for default width (`0.8`). `label` and `color` may be `NULL` or empty.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`label`, `color`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`x`, `h`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_bar(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    h: *const f64,
    n: usize,
    width: f64,
    label: *const c_char,
    color: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !width.is_finite() {
            return Err(format!("bar width must be finite, got {width}"));
        }
        let positions = unsafe { copy_f64_slice(x, n, "x") }?;
        let heights = unsafe { copy_f64_slice(h, n, "h") }?;
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let resolved_color = resolve_axes_color(&fig.spec, ax_idx, col_str.as_deref())?;
        let (patch_edgecolor, patch_linewidth) = {
            let theme = fig.spec.effective_theme_cow();
            (theme.patch_edgecolor, theme.patch_linewidth)
        };
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let bar_w = if width > 0.0 { width } else { 0.8 };
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Bar {
            positions,
            heights,
            bottoms: None,
            width: bar_w,
            horizontal: false,
            color: resolved_color,
            edgecolor: Some(patch_edgecolor),
            edgewidth: patch_linewidth,
            alpha: 1.0,
            label: lbl,
            category_labels: None,
            hatch: HatchPattern::None,
            zorder,
        });
        Ok(())
    })
}

/// Add a vertical or horizontal bar series with optional [`PlotatoBarOpts`] styling to subplot `ax_idx`.
///
/// `opts` may be `NULL` for defaults. Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`label`, `color`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`x`, `h`, `opts`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_bar_styled(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    h: *const f64,
    n: usize,
    width: f64,
    label: *const c_char,
    color: *const c_char,
    opts: *const PlotatoBarOpts,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !width.is_finite() {
            return Err(format!("bar width must be finite, got {width}"));
        }
        let positions = unsafe { copy_f64_slice(x, n, "x") }?;
        let heights = unsafe { copy_f64_slice(h, n, "h") }?;
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let (horizontal, bottoms, hatch, category_labels) =
            if let Some(o) = unsafe { opts.as_ref() } {
                let horiz = o.horizontal != 0;
                let bots = if o.bottoms.is_null() {
                    None
                } else {
                    Some(unsafe { copy_f64_slice(o.bottoms, n, "bottoms") }?)
                };
                let ht = match unsafe { cstr_nonempty(o.hatch, "hatch") }? {
                    Some(s) => HatchPattern::from_str_spec(&s)
                        .ok_or_else(|| format!("unknown hatch pattern: {s}"))?,
                    None => HatchPattern::None,
                };
                let cats = if o.category_labels.is_null() {
                    None
                } else {
                    Some(unsafe { copy_cstr_array(o.category_labels, n, "category_labels") }?)
                };
                (horiz, bots, ht, cats)
            } else {
                (false, None, HatchPattern::None, None)
            };

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let resolved_color = match col_str.as_deref() {
            Some(c) => {
                let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?
            }
            None => ax.next_cycle_color(&theme),
        };
        let bar_w = if width > 0.0 { width } else { 0.8 };
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            width: bar_w,
            horizontal,
            color: resolved_color,
            edgecolor: Some(theme.patch_edgecolor),
            edgewidth: theme.patch_linewidth,
            alpha: 1.0,
            label: lbl,
            category_labels,
            hatch,
            zorder,
        });
        Ok(())
    })
}

/// Add a 2D heatmap (`nrows * ncols` row-major values) to subplot `ax_idx`.
///
/// `cmap` may be `NULL` or empty to use the theme's default sequential colormap.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`cmap`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`z`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_heatmap(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    z: *const f64,
    nrows: usize,
    ncols: usize,
    cmap: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if nrows == 0 || ncols == 0 {
            return Err(format!(
                "heatmap nrows ({nrows}) and ncols ({ncols}) must be >= 1"
            ));
        }
        let total = nrows
            .checked_mul(ncols)
            .ok_or_else(|| format!("heatmap dimensions overflow: {nrows}x{ncols}"))?;
        let data = unsafe { copy_f64_slice(z, total, "z") }?;

        let cmap_name = match unsafe { cstr_nonempty_ref(cmap, "cmap") }? {
            Some(name) => {
                fig.spec
                    .validate_colormap(name)
                    .map_err(|e| e.to_string())?;
                name.to_owned()
            }
            None => {
                let name = fig.spec.effective_theme_cow().cmap_sequential.clone();
                fig.spec
                    .validate_colormap(&name)
                    .map_err(|e| e.to_string())?;
                name
            }
        };

        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Image {
            data,
            nrows,
            ncols,
            extent: None,
            colormap: cmap_name,
            vmin: None,
            vmax: None,
            origin_lower: false,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder,
        });
        Ok(())
    })
}

/// Add a 2D heatmap with optional [`PlotatoHeatmapOpts`] styling to subplot `ax_idx`.
///
/// `opts` may be `NULL` for defaults (`vmin`/`vmax` `NaN` = auto).
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`cmap`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`z`, `opts`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_heatmap_styled(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    z: *const f64,
    nrows: usize,
    ncols: usize,
    cmap: *const c_char,
    opts: *const PlotatoHeatmapOpts,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if nrows == 0 || ncols == 0 {
            return Err(format!(
                "heatmap nrows ({nrows}) and ncols ({ncols}) must be >= 1"
            ));
        }
        let total = nrows
            .checked_mul(ncols)
            .ok_or_else(|| format!("heatmap dimensions overflow: {nrows}x{ncols}"))?;
        let data = unsafe { copy_f64_slice(z, total, "z") }?;

        let (vmin, vmax, extent, origin_lower, interpolation) =
            if let Some(o) = unsafe { opts.as_ref() } {
                if o.vmin.is_infinite() || o.vmax.is_infinite() {
                    return Err(format!(
                        "heatmap vmin/vmax must be finite or NaN, got ({}, {})",
                        o.vmin, o.vmax
                    ));
                }
                let vmin_opt = (!o.vmin.is_nan()).then_some(o.vmin);
                let vmax_opt = (!o.vmax.is_nan()).then_some(o.vmax);
                let ext = if o.has_extent != 0 {
                    if o.extent.iter().any(|v| !v.is_finite()) {
                        return Err("heatmap extent values must all be finite".to_string());
                    }
                    Some(o.extent)
                } else {
                    None
                };
                let interp = match unsafe { cstr_nonempty(o.interpolation, "interpolation") }? {
                    Some(s) => parse_interpolation(&s)?,
                    None => Interpolation::Nearest,
                };
                (vmin_opt, vmax_opt, ext, o.origin_lower != 0, interp)
            } else {
                (None, None, None, false, Interpolation::Nearest)
            };

        let theme = fig.spec.effective_theme();
        let cmap_name = match unsafe { cstr_nonempty(cmap, "cmap") }? {
            Some(name) => name,
            None => theme.cmap_sequential.clone(),
        };
        fig.spec
            .validate_colormap(&cmap_name)
            .map_err(|e| e.to_string())?;

        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Image {
            data,
            nrows,
            ncols,
            extent,
            colormap: cmap_name,
            vmin,
            vmax,
            origin_lower,
            interpolation,
            alpha: 1.0,
            label: None,
            zorder,
        });
        Ok(())
    })
}

/// Add a 1D histogram series to subplot `ax_idx`.
///
/// Pass `bins == 0` for automatic bin selection; `density != 0` normalizes to a probability density.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`label`, `color`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`values`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_hist(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    values: *const f64,
    n: usize,
    bins: usize,
    density: i32,
    label: *const c_char,
    color: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let vals = unsafe { copy_f64_slice(values, n, "values") }?;
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let resolved_color = match col_str.as_deref() {
            Some(c) => {
                let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?
            }
            None => ax.next_cycle_color(&theme),
        };
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Histogram {
            values: vals,
            bins,
            range: None,
            density: density != 0,
            cumulative: false,
            horizontal: false,
            color: resolved_color,
            edgecolor: Some(theme.patch_edgecolor),
            alpha: 1.0,
            label: lbl,
            hatch: HatchPattern::None,
            zorder,
        });
        Ok(())
    })
}

/// Add a 2D error-bar series to subplot `ax_idx`.
///
/// `yerr` may be `NULL` or an array of length `n`. Pass `linewidth <= 0.0` for theme default.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`label`, `color`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`x`, `y`, `yerr`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_errorbar(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    yerr: *const f64,
    n: usize,
    label: *const c_char,
    color: *const c_char,
    linewidth: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !linewidth.is_finite() {
            return Err(format!(
                "errorbar linewidth must be finite, got {linewidth}"
            ));
        }
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let ys = unsafe { copy_f64_slice(y, n, "y") }?;
        let yerrs = if yerr.is_null() {
            None
        } else {
            Some(unsafe { copy_f64_slice(yerr, n, "yerr") }?)
        };
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let resolved_color = match col_str.as_deref() {
            Some(c) => {
                let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?
            }
            None => ax.next_cycle_color(&theme),
        };
        let lw = if linewidth > 0.0 {
            linewidth
        } else {
            theme.line_width
        };
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::ErrorBar {
            x: xs,
            y: ys,
            xerr: None,
            yerr: yerrs,
            color: resolved_color,
            linewidth: lw,
            capsize: 3.0,
            xerr_low: None,
            yerr_low: None,
            ecolor: None,
            elinewidth: None,
            capthick: None,
            marker: MarkerShape::Circle,
            markersize: theme.marker_size,
            alpha: 1.0,
            label: lbl,
            zorder,
        });
        Ok(())
    })
}

mod extra;
pub use extra::*;
