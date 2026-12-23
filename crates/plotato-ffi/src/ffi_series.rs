//! FFI core 1D/2D series, ternary diagrams, cards, and statistical distributions.

use crate::prelude::*;
use crate::*;

/// Add a 2D line series to subplot `ax_idx`.
///
/// `label` and `color` may be `NULL` or empty for defaults. Pass `linewidth <= 0.0` to use
/// the theme default line width. Returns `0` on success, `-1` on error.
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !linewidth.is_finite() {
            return Err(format!("linewidth must be finite, got {linewidth}"));
        }
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let ys = unsafe { copy_f64_slice(y, n, "y") }?;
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
        ax.series.push(SeriesSpec::Line {
            x: xs,
            y: ys,
            label: lbl,
            color: resolved_color,
            linewidth: lw,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: theme.marker_size,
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !linewidth.is_finite() {
            return Err(format!("linewidth must be finite, got {linewidth}"));
        }
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let ys = unsafe { copy_f64_slice(y, n, "y") }?;
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let (linestyle, marker, alpha, step) =
            if let Some(o) = unsafe { opts.as_ref() } {
                let ls = match unsafe { cstr_nonempty(o.linestyle, "linestyle") }? {
                    Some(s) => LineStyle::from_str_spec(&s)
                        .ok_or_else(|| format!("unknown linestyle: {s}"))?,
                    None => LineStyle::Solid,
                };
                let mk = match unsafe { cstr_nonempty(o.marker, "marker") }? {
                    Some(s) => MarkerShape::from_str_spec(&s)
                        .ok_or_else(|| format!("unknown marker: {s}"))?,
                    None => MarkerShape::None,
                };
                let a = parse_opt_alpha(o.alpha, 1.0)?;
                let st = match unsafe { cstr_nonempty(o.step, "step") }? {
                    Some(s) => parse_step_mode(&s)?,
                    None => StepMode::None,
                };
                (ls, mk, a, st)
            } else {
                (LineStyle::Solid, MarkerShape::None, 1.0, StepMode::None)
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
        let lw = if linewidth > 0.0 {
            linewidth
        } else {
            theme.line_width
        };
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Line {
            x: xs,
            y: ys,
            label: lbl,
            color: resolved_color,
            linewidth: lw,
            linestyle,
            marker,
            markersize: theme.marker_size,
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !size.is_finite() {
            return Err(format!("scatter size must be finite, got {size}"));
        }
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let ys = unsafe { copy_f64_slice(y, n, "y") }?;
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
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: theme.patch_linewidth,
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !width.is_finite() {
            return Err(format!("bar width must be finite, got {width}"));
        }
        let positions = unsafe { copy_f64_slice(x, n, "x") }?;
        let heights = unsafe { copy_f64_slice(h, n, "h") }?;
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
        let bar_w = if width > 0.0 { width } else { 0.8 };
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Bar {
            positions,
            heights,
            bottoms: None,
            width: bar_w,
            horizontal: false,
            color: resolved_color,
            edgecolor: Some(theme.patch_edgecolor),
            edgewidth: theme.patch_linewidth,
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if nrows == 0 || ncols == 0 {
            return Err(format!(
                "heatmap nrows ({nrows}) and ncols ({ncols}) must be >= 1"
            ));
        }
        let total = nrows
            .checked_mul(ncols)
            .ok_or_else(|| format!("heatmap dimensions overflow: {nrows}x{ncols}"))?;
        let data = unsafe { copy_f64_slice(z, total, "z") }?;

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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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

/// Add a shaded fill-between band between `y1` and `y2` along `x` to subplot `ax_idx`.
///
/// `y2` may be `NULL` to fill against `0.0`. Pass `alpha <= 0.0` or `NaN` for default (`0.35`).
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_fill_between(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y1: *const f64,
    y2: *const f64,
    n: usize,
    label: *const c_char,
    color: *const c_char,
    alpha: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let resolved_alpha = parse_opt_alpha(alpha, 0.35)?;
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let y1s = unsafe { copy_f64_slice(y1, n, "y1") }?;
        let y2s = if y2.is_null() {
            vec![0.0; n]
        } else {
            unsafe { copy_f64_slice(y2, n, "y2") }?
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
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::FillBetween {
            x: xs,
            y1: y1s,
            y2: y2s,
            color: resolved_color,
            alpha: resolved_alpha,
            edgecolor: None,
            edgewidth: theme.patch_linewidth,
            label: lbl,
            hatch: HatchPattern::None,
            zorder,
        });
        Ok(())
    })
}

/// Add line (`filled == 0`) or filled (`filled != 0`) contours to subplot `ax_idx`.
///
/// `x` has length `ncols`, `y` has length `nrows`, and row-major `z` has length `nrows * ncols`.
/// If `levels` is `NULL`, `n_levels` auto-levels are computed (`n_levels == 0` defaults to 8).
/// `extend` accepts `NULL`/`""`/`"neither"`, `"min"`, `"max"`, or `"both"`.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_contour(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    z: *const f64,
    nrows: usize,
    ncols: usize,
    levels: *const f64,
    n_levels: usize,
    filled: i32,
    extend: *const c_char,
    cmap: *const c_char,
    alpha: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if nrows == 0 || ncols == 0 {
            return Err(format!(
                "contour nrows ({nrows}) and ncols ({ncols}) must be >= 1"
            ));
        }
        let resolved_alpha = parse_opt_alpha(alpha, 1.0)?;
        let total = nrows
            .checked_mul(ncols)
            .ok_or_else(|| format!("contour dimensions overflow: {nrows}x{ncols}"))?;
        let xs = unsafe { copy_f64_slice(x, ncols, "x") }?;
        let ys = unsafe { copy_f64_slice(y, nrows, "y") }?;
        let zs = unsafe { copy_f64_slice(z, total, "z") }?;
        let levels_vec = if levels.is_null() {
            auto_contour_levels(&zs, if n_levels > 0 { n_levels } else { 8 })
        } else if n_levels == 0 {
            auto_contour_levels(&zs, 8)
        } else {
            unsafe { copy_f64_slice(levels, n_levels, "levels") }?
        };
        let parsed_extend = match unsafe { cstr_nonempty(extend, "extend") }? {
            Some(s) => parse_contour_extend(&s)?,
            None => ColorbarExtend::Neither,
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
        ax.series.push(SeriesSpec::Contour {
            x: xs,
            y: ys,
            z: zs,
            nrows,
            ncols,
            levels: levels_vec,
            filled: filled != 0,
            extend: parsed_extend,
            colormap: cmap_name,
            vmin: None,
            vmax: None,
            linewidth: 1.0,
            linestyles: None,
            alpha: resolved_alpha,
            label: None,
            zorder,
        });
        Ok(())
    })
}

/// Configure subplot `axes_id` as a native ternary simplex diagram.
///
/// Pass `scale <= 0.0` for default (`1.0`), `nticks == 0` for default (`5`).
/// `tlabel`, `llabel`, and `rlabel` may be `NULL` or empty to omit vertex labels.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_ternary(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    scale: f64,
    nticks: u32,
    tlabel: *const c_char,
    llabel: *const c_char,
    rlabel: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !scale.is_finite() {
            return Err(format!("ternary scale must be finite, got {scale}"));
        }
        let tl = unsafe { cstr_nonempty(tlabel, "tlabel") }?;
        let ll = unsafe { cstr_nonempty(llabel, "llabel") }?;
        let rl = unsafe { cstr_nonempty(rlabel, "rlabel") }?;

        let dark = is_dark_theme(&fig.spec.effective_theme());
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let cfg = TernaryConfig {
            scale: if scale > 0.0 { scale } else { 1.0 },
            nticks: if nticks > 0 { nticks as usize } else { 5 },
            tlabel: tl,
            llabel: ll,
            rlabel: rl,
            ..TernaryConfig::default()
        };
        apply_ternary_frame(ax, &cfg, dark);
        Ok(())
    })
}

/// Project barycentric `(t, l, r)` points of length `len` onto the equilateral ternary
/// simplex and add them as a scatter series on subplot `axes_id`.
///
/// `color` may be `NULL` or empty to use the next cycle color. Pass `size <= 0.0` for
/// the theme default marker area (`pt^2`). Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_ternary_scatter(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    t: *const f64,
    l: *const f64,
    r: *const f64,
    len: usize,
    color: *const c_char,
    size: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !size.is_finite() {
            return Err(format!("ternary scatter size must be finite, got {size}"));
        }
        let ts = unsafe { copy_f64_slice(t, len, "t") }?;
        let ls = unsafe { copy_f64_slice(l, len, "l") }?;
        let rs = unsafe { copy_f64_slice(r, len, "r") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let (xs, ys) = barycentric_to_cartesian_slice(&ts, &ls, &rs, None);

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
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
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: theme.patch_linewidth,
            alpha: 1.0,
            label: None,
            zorder,
            source_len: None,
            source_indices: None,
        });
        Ok(())
    })
}

/// Add a rounded callout card with optional `title`, `body`, and `accent` color at
/// `(x, y, w, h)` on subplot `axes_id`.
///
/// `title`, `body`, and `accent` may be `NULL` or empty. Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_card(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    title: *const c_char,
    body: *const c_char,
    accent: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !x.is_finite() || !y.is_finite() || !w.is_finite() || !h.is_finite() {
            return Err("card coordinates and dimensions must be finite".to_string());
        }
        let title_str = unsafe { cstr_nonempty(title, "title") }?;
        let body_str = unsafe { cstr_nonempty(body, "body") }?;
        let accent_str = unsafe { cstr_nonempty(accent, "accent") }?;

        let theme = fig.spec.effective_theme();
        let dark = is_dark_theme(&theme);
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let accent_color = match accent_str.as_deref() {
            Some(c) => {
                let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                Some(parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?)
            }
            None => None,
        };
        let mut card = CardSpec::new(x, y, w, h);
        card.title = title_str;
        card.body = body_str;
        card.accent = accent_color;
        apply_card(ax, &card, dark);
        Ok(())
    })
}

/// Add a deterministic collision-avoiding beeswarm plot to subplot `axes_id`.
///
/// `group_values` concatenates all `n_groups` sample groups according to `group_lens`.
/// `group_labels` may be `NULL`, or an array of `n_groups` optional UTF-8 strings.
/// Pass `max_width <= 0.0` for default (`0.72`), `marker_size <= 0.0` for default (`22.0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_beeswarm(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    group_values: *const f64,
    group_lens: *const usize,
    group_labels: *const *const c_char,
    n_groups: usize,
    max_width: f64,
    marker_size: f64,
    horizontal: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !max_width.is_finite() {
            return Err(format!("invalid max_width: {max_width}"));
        }
        if !marker_size.is_finite() {
            return Err(format!("invalid marker_size: {marker_size}"));
        }
        let lens =
            unsafe { copy_usize_slice(group_lens, n_groups, MAX_CATEGORICAL_CELLS, "group_lens") }?;
        let mut total_len = 0usize;
        for &len in &lens {
            total_len = total_len
                .checked_add(len)
                .ok_or_else(|| "total beeswarm sample count overflowed usize".to_string())?;
        }
        let flat_vals = unsafe { copy_f64_slice(group_values, total_len, "group_values") }?;
        let labels = unsafe { copy_cstr_array(group_labels, n_groups, "group_labels") }?;

        let mut groups: Vec<(&str, &[f64])> = Vec::with_capacity(n_groups);
        let mut offset = 0usize;
        for (i, &len) in lens.iter().enumerate() {
            groups.push((labels[i].as_str(), &flat_vals[offset..offset + len]));
            offset += len;
        }

        let mut cfg = BeeswarmConfig {
            horizontal: horizontal != 0,
            ..BeeswarmConfig::default()
        };
        if max_width > 0.0 {
            cfg.max_width = max_width;
        }
        if marker_size > 0.0 {
            cfg.marker_size = marker_size;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_beeswarm_with_theme(ax, &groups, &cfg, &theme);
        Ok(())
    })
}

/// Add a dodged grouped boxplot to subplot `axes_id`.
///
/// `cell_lens` has length `n_hues * n_categories` in hue-major order and `cell_values`
/// concatenates all samples in that order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_grouped_boxplot(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    category_labels: *const *const c_char,
    n_categories: usize,
    hue_labels: *const *const c_char,
    n_hues: usize,
    cell_values: *const f64,
    cell_lens: *const usize,
    group_width: f64,
    horizontal: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !group_width.is_finite() {
            return Err(format!("invalid group_width: {group_width}"));
        }
        let n_cells = n_hues
            .checked_mul(n_categories)
            .ok_or_else(|| "grouped boxplot cell count overflowed usize".to_string())?;
        let lens =
            unsafe { copy_usize_slice(cell_lens, n_cells, MAX_CATEGORICAL_CELLS, "cell_lens") }?;
        let mut total_len = 0usize;
        for &len in &lens {
            total_len = total_len
                .checked_add(len)
                .ok_or_else(|| "total grouped boxplot sample count overflowed usize".to_string())?;
        }
        let flat_vals = unsafe { copy_f64_slice(cell_values, total_len, "cell_values") }?;
        let cat_owned =
            unsafe { copy_cstr_array(category_labels, n_categories, "category_labels") }?;
        let hue_owned = unsafe { copy_cstr_array(hue_labels, n_hues, "hue_labels") }?;

        let cat_refs: Vec<&str> = cat_owned.iter().map(String::as_str).collect();
        let mut per_hue_slices: Vec<Vec<&[f64]>> = Vec::with_capacity(n_hues);
        let mut offset = 0usize;
        for h in 0..n_hues {
            let mut row = Vec::with_capacity(n_categories);
            for c in 0..n_categories {
                let len = lens[h * n_categories + c];
                row.push(&flat_vals[offset..offset + len]);
                offset += len;
            }
            per_hue_slices.push(row);
        }
        let hue_groups: Vec<(&str, &[&[f64]])> = hue_owned
            .iter()
            .zip(per_hue_slices.iter())
            .map(|(lbl, slices)| (lbl.as_str(), slices.as_slice()))
            .collect();

        let mut cfg = GroupedBoxConfig {
            horizontal: horizontal != 0,
            ..GroupedBoxConfig::default()
        };
        if group_width > 0.0 {
            cfg.group_width = group_width;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_grouped_boxplot(ax, &cat_refs, &hue_groups, &cfg, &theme);
        Ok(())
    })
}

/// Add a dodged grouped violin plot to subplot `axes_id`.
///
/// `cell_lens` has length `n_hues * n_categories` in hue-major order and `cell_values`
/// concatenates all samples in that order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_grouped_violin(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    category_labels: *const *const c_char,
    n_categories: usize,
    hue_labels: *const *const c_char,
    n_hues: usize,
    cell_values: *const f64,
    cell_lens: *const usize,
    group_width: f64,
    horizontal: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !group_width.is_finite() {
            return Err(format!("invalid group_width: {group_width}"));
        }
        let n_cells = n_hues
            .checked_mul(n_categories)
            .ok_or_else(|| "grouped violin cell count overflowed usize".to_string())?;
        let lens =
            unsafe { copy_usize_slice(cell_lens, n_cells, MAX_CATEGORICAL_CELLS, "cell_lens") }?;
        let mut total_len = 0usize;
        for &len in &lens {
            total_len = total_len
                .checked_add(len)
                .ok_or_else(|| "total grouped violin sample count overflowed usize".to_string())?;
        }
        let flat_vals = unsafe { copy_f64_slice(cell_values, total_len, "cell_values") }?;
        let cat_owned =
            unsafe { copy_cstr_array(category_labels, n_categories, "category_labels") }?;
        let hue_owned = unsafe { copy_cstr_array(hue_labels, n_hues, "hue_labels") }?;

        let cat_refs: Vec<&str> = cat_owned.iter().map(String::as_str).collect();
        let mut per_hue_slices: Vec<Vec<&[f64]>> = Vec::with_capacity(n_hues);
        let mut offset = 0usize;
        for h in 0..n_hues {
            let mut row = Vec::with_capacity(n_categories);
            for c in 0..n_categories {
                let len = lens[h * n_categories + c];
                row.push(&flat_vals[offset..offset + len]);
                offset += len;
            }
            per_hue_slices.push(row);
        }
        let hue_groups: Vec<(&str, &[&[f64]])> = hue_owned
            .iter()
            .zip(per_hue_slices.iter())
            .map(|(lbl, slices)| (lbl.as_str(), slices.as_slice()))
            .collect();

        let mut cfg = GroupedViolinConfig {
            horizontal: horizontal != 0,
            ..GroupedViolinConfig::default()
        };
        if group_width > 0.0 {
            cfg.group_width = group_width;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_grouped_violin(ax, &cat_refs, &hue_groups, &cfg, &theme);
        Ok(())
    })
}

/// Add a publication-grade raincloud plot (half-KDE cloud + compact quartile box
/// + deterministic beeswarm rain) to subplot `axes_id`.
///
/// `group_values` concatenates all `n_groups` sample groups according to `group_lens`.
/// `group_labels` may be `NULL`, or an array of `n_groups` optional UTF-8 strings.
/// Pass `width <= 0.0` for default (`0.38`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_raincloud(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    group_values: *const f64,
    group_lens: *const usize,
    group_labels: *const *const c_char,
    n_groups: usize,
    horizontal: i32,
    width: f64,
    show_box: i32,
    show_means: i32,
    show_rain: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !width.is_finite() {
            return Err(format!("invalid raincloud width: {width}"));
        }
        let lens =
            unsafe { copy_usize_slice(group_lens, n_groups, MAX_CATEGORICAL_CELLS, "group_lens") }?;
        let mut total_len = 0usize;
        for &len in &lens {
            total_len = total_len
                .checked_add(len)
                .ok_or_else(|| "total raincloud sample count overflowed usize".to_string())?;
        }
        let flat_vals = unsafe { copy_f64_slice(group_values, total_len, "group_values") }?;
        let labels = unsafe { copy_cstr_array(group_labels, n_groups, "group_labels") }?;

        let mut groups: Vec<(&str, &[f64])> = Vec::with_capacity(n_groups);
        let mut offset = 0usize;
        for (i, &len) in lens.iter().enumerate() {
            groups.push((labels[i].as_str(), &flat_vals[offset..offset + len]));
            offset += len;
        }

        let mut cfg = RaincloudConfig {
            horizontal: horizontal != 0,
            show_box: show_box != 0,
            show_means: show_means != 0,
            show_rain: show_rain != 0,
            ..RaincloudConfig::default()
        };
        if width > 0.0 {
            cfg.width = width;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_raincloud(ax, &groups, &cfg, &theme);
        Ok(())
    })
}

/// Add a stacked overlapping KDE ridgeline (joy) plot to subplot `axes_id`.
///
/// `group_values` concatenates all `n_groups` sample groups according to `group_lens`.
/// `group_labels` may be `NULL`, or an array of `n_groups` optional UTF-8 strings.
/// Pass `overlap <= 0.0` for default (`1.5`), `bandwidth <= 0.0` for automatic Silverman
/// bandwidth, and `cmap == NULL`/empty for the active theme color cycle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_ridgeline(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    group_values: *const f64,
    group_lens: *const usize,
    group_labels: *const *const c_char,
    n_groups: usize,
    overlap: f64,
    bandwidth: f64,
    show_medians: i32,
    cmap: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !overlap.is_finite() {
            return Err(format!("invalid ridgeline overlap: {overlap}"));
        }
        if !bandwidth.is_finite() {
            return Err(format!("invalid ridgeline bandwidth: {bandwidth}"));
        }
        let lens =
            unsafe { copy_usize_slice(group_lens, n_groups, MAX_CATEGORICAL_CELLS, "group_lens") }?;
        let mut total_len = 0usize;
        for &len in &lens {
            total_len = total_len
                .checked_add(len)
                .ok_or_else(|| "total ridgeline sample count overflowed usize".to_string())?;
        }
        let flat_vals = unsafe { copy_f64_slice(group_values, total_len, "group_values") }?;
        let labels = unsafe { copy_cstr_array(group_labels, n_groups, "group_labels") }?;
        let cmap_opt = unsafe { cstr_nonempty(cmap, "cmap") }?;

        let resolved_colors = if let Some(ref cmap_name) = cmap_opt {
            let cm = fig
                .spec
                .resolve_colormap(cmap_name)
                .map_err(|e| e.to_string())?;
            if n_groups > 0 {
                Some(
                    (0..n_groups)
                        .map(|i| {
                            let t = if n_groups == 1 {
                                0.5
                            } else {
                                0.08 + 0.84 * (i as f64 / (n_groups - 1) as f64)
                            };
                            cm.sample(t)
                        })
                        .collect(),
                )
            } else {
                None
            }
        } else {
            None
        };

        let mut groups: Vec<(&str, &[f64])> = Vec::with_capacity(n_groups);
        let mut offset = 0usize;
        for (i, &len) in lens.iter().enumerate() {
            groups.push((labels[i].as_str(), &flat_vals[offset..offset + len]));
            offset += len;
        }

        let mut cfg = RidgelineConfig {
            bandwidth: (bandwidth > 0.0).then_some(bandwidth),
            show_medians: show_medians != 0,
            colormap: cmap_opt,
            colors: resolved_colors,
            ..RidgelineConfig::default()
        };
        if overlap > 0.0 {
            cfg.overlap = overlap;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_ridgeline(ax, &groups, &cfg, &theme);
        Ok(())
    })
}
