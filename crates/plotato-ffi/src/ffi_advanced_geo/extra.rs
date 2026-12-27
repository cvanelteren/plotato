use super::*;

/// Add a native radar / spider chart to subplot `axes_id`.
///
/// `axes_labels` may be `NULL` (defaults to `"V0"`, `"V1"`, ...) or an array of `n_axes` (`>= 3`)
/// UTF-8 labels. `series_labels` may be `NULL` or an array of `n_series` UTF-8 labels.
/// `series_flat` is a row-major `n_series * n_axes` array of values.
/// Pass `n_rings == 0` for default (`4`), `circular != 0` for circular grid rings,
/// `fill_alpha < 0.0` for default (`0.24`), and `fill_alpha == 0.0` for outline-only series.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null string array pointer (`axes_labels`, `series_labels`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`series_flat`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_radar(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    axes_labels: *const *const c_char,
    n_axes: usize,
    series_labels: *const *const c_char,
    series_flat: *const f64,
    n_series: usize,
    n_rings: u32,
    circular: i32,
    fill_alpha: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !fill_alpha.is_finite() {
            return Err(format!("radar fill_alpha must be finite, got {fill_alpha}"));
        }
        if n_axes < 3 {
            return Err(format!("radar requires at least 3 axes, got {n_axes}"));
        }
        let total = n_series
            .checked_mul(n_axes)
            .ok_or_else(|| format!("radar matrix dimensions overflow: {n_series}x{n_axes}"))?;
        let flat = unsafe { copy_f64_slice(series_flat, total, "series_flat") }?;

        let ax_lbl_owned = if axes_labels.is_null() {
            Vec::new()
        } else {
            unsafe { copy_cstr_array(axes_labels, n_axes, "axes_labels") }?
        };
        let ax_lbl_refs: Vec<&str> = ax_lbl_owned.iter().map(String::as_str).collect();

        let ser_lbl_owned = if series_labels.is_null() {
            vec![String::new(); n_series]
        } else {
            unsafe { copy_cstr_array(series_labels, n_series, "series_labels") }?
        };
        let series_vec: Vec<(&str, &[f64])> = (0..n_series)
            .map(|s| {
                (
                    ser_lbl_owned[s].as_str(),
                    &flat[s * n_axes..(s + 1) * n_axes],
                )
            })
            .collect();

        let mut cfg = RadarConfig {
            circular: circular != 0,
            ..RadarConfig::default()
        };
        if n_rings > 0 {
            cfg.n_rings = n_rings as usize;
        }
        if fill_alpha == 0.0 {
            cfg.fill = false;
            cfg.fill_alpha = 0.0;
        } else if fill_alpha > 0.0 {
            cfg.fill = true;
            cfg.fill_alpha = (fill_alpha as f32).clamp(0.0, 1.0);
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_radar(ax, &ax_lbl_refs, &series_vec, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add Strogatz-style equilibrium and bifurcation markers to subplot `ax_idx`.
///
/// `stability_codes`: `1=Stable`, `-1=Unstable`, `0=Saddle`, `2=Bifurcation`.
/// `labels` may be `NULL` or an array of `n` optional UTF-8 strings.
/// `color` may be `NULL`/empty; `marker_size <= 0.0` uses default (`48.0`).
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`color`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null string array pointer (`labels`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`x`, `y`, `stability_codes`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_fixed_points(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    stability_codes: *const i32,
    labels: *const *const c_char,
    n: usize,
    color: *const c_char,
    marker_size: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !marker_size.is_finite() {
            return Err(format!(
                "fixed_points marker_size must be finite, got {marker_size}"
            ));
        }
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let ys = unsafe { copy_f64_slice(y, n, "y") }?;
        let codes = unsafe { copy_i32_slice(stability_codes, n, "stability_codes") }?;
        let lbls = if labels.is_null() {
            vec![String::new(); n]
        } else {
            unsafe { copy_cstr_array(labels, n, "labels") }?
        };
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
        let parsed_color = col_str
            .as_deref()
            .map(|c| parse_color_with_cycle(c, cycle).map_err(|e| e.to_string()))
            .transpose()?;

        let mut points = Vec::with_capacity(n);
        for i in 0..n {
            let stability = StabilityKind::from_code(codes[i]).map_err(|e| e.to_string())?;
            let mut pt = FixedPoint::new(xs[i], ys[i], stability);
            if !lbls[i].trim().is_empty() {
                pt.label = Some(lbls[i].clone());
            }
            points.push(pt);
        }

        let mut cfg = FixedPointsConfig {
            color: parsed_color,
            ..FixedPointsConfig::default()
        };
        if marker_size > 0.0 {
            cfg.marker_size = marker_size;
        }
        apply_fixed_points(ax, &points, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a bifurcation branch `(x, y)` partitioned by `stable_flags` (`!= 0` stable, `0` unstable)
/// with zero-gap transition midpoints to subplot `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`color`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`x`, `y`, `stable_flags`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_bifurcation(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    stable_flags: *const i32,
    n: usize,
    color: *const c_char,
    linewidth: f64,
    mark_bifurcations: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !linewidth.is_finite() {
            return Err(format!(
                "bifurcation linewidth must be finite, got {linewidth}"
            ));
        }
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let ys = unsafe { copy_f64_slice(y, n, "y") }?;
        let flags = unsafe { copy_i32_slice(stable_flags, n, "stable_flags") }?;
        let stable: Vec<bool> = flags.into_iter().map(|v| v != 0).collect();
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
        let parsed_color = col_str
            .as_deref()
            .map(|c| parse_color_with_cycle(c, cycle).map_err(|e| e.to_string()))
            .transpose()?;

        let mut cfg = BifurcationConfig {
            color: parsed_color,
            mark_bifurcations: mark_bifurcations != 0,
            ..BifurcationConfig::default()
        };
        if linewidth > 0.0 {
            cfg.linewidth = linewidth;
        }
        apply_bifurcation(ax, &xs, &ys, &stable, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a phase-space trajectory `(x, y)` with normalized arc-length directional arrowheads
/// to subplot `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`color`, `label`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`x`, `y`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_trajectory(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    n: usize,
    color: *const c_char,
    linewidth: f64,
    n_arrows: usize,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !linewidth.is_finite() {
            return Err(format!(
                "trajectory linewidth must be finite, got {linewidth}"
            ));
        }
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let ys = unsafe { copy_f64_slice(y, n, "y") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let lbl_str = unsafe { cstr_nonempty(label, "label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
        let parsed_color = col_str
            .as_deref()
            .map(|c| parse_color_with_cycle(c, cycle).map_err(|e| e.to_string()))
            .transpose()?;

        let mut cfg = TrajectoryConfig {
            color: parsed_color,
            n_arrows,
            label: lbl_str,
            ..TrajectoryConfig::default()
        };
        if linewidth > 0.0 {
            cfg.linewidth = linewidth;
        }
        apply_trajectory(ax, &xs, &ys, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Apply a curated cartographic basemap preset (`"physical"`, `"dark"`, `"minimal"`,
/// `"voyager"`, `"ocean"`, `"blueprint"`, and common aliases) to subplot `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`preset`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_basemap(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    preset: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let preset_name = unsafe { cstr_nonempty(preset, "preset") }?
            .ok_or_else(|| "basemap preset must be non-null and non-empty".to_string())?;
        let parsed = BasemapPreset::from_name(&preset_name).map_err(|e| e.to_string())?;
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        ax.apply_basemap(parsed);
        Ok(())
    })
}

/// Add a global country-level choropleth over the bundled Natural Earth 110m countries
/// to subplot `ax_idx`.
///
/// Pass `NaN` for `vmin` and/or `vmax` to auto-scale from finite values.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`colormap`, `missing_color`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null string array pointer (`codes`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`values`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_country_choropleth(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    codes: *const *const c_char,
    values: *const f64,
    n: usize,
    colormap: *const c_char,
    vmin: f64,
    vmax: f64,
    missing_color: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if vmin.is_infinite() || vmax.is_infinite() {
            return Err(format!(
                "choropleth vmin/vmax must be finite or NaN, got ({vmin}, {vmax})"
            ));
        }
        if n > 0 && codes.is_null() {
            return Err(format!("null pointer for `codes` with length {n}"));
        }
        let code_strs = unsafe { copy_cstr_array(codes, n, "codes") }?;
        let vals = unsafe { copy_f64_slice(values, n, "values") }?;
        let cmap_opt = unsafe { cstr_nonempty(colormap, "colormap") }?;
        let missing_opt = unsafe { cstr_nonempty(missing_color, "missing_color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
        let parsed_missing = missing_opt
            .as_deref()
            .map(|c| parse_color_with_cycle(c, cycle).map_err(|e| e.to_string()))
            .transpose()?;

        let mut cfg = ChoroplethConfig {
            vmin: (!vmin.is_nan()).then_some(vmin),
            vmax: (!vmax.is_nan()).then_some(vmax),
            missing_color: parsed_missing,
            ..ChoroplethConfig::default()
        };
        if let Some(cm) = cmap_opt {
            cfg.colormap = cm;
        }

        let pairs: Vec<(&str, f64)> = code_strs
            .iter()
            .zip(vals.iter())
            .map(|(c, &v)| (c.as_str(), v))
            .collect();
        apply_country_choropleth(ax, &pairs, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Parse a GeoJSON document and add a choropleth keyed by `value_property` to subplot `ax_idx`.
///
/// Pass `NaN` for `vmin` and/or `vmax` to auto-scale from finite feature values.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`geojson`, `value_property`, `colormap`, `missing_color`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_geojson_choropleth(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    geojson: *const c_char,
    value_property: *const c_char,
    colormap: *const c_char,
    vmin: f64,
    vmax: f64,
    missing_color: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if vmin.is_infinite() || vmax.is_infinite() {
            return Err(format!(
                "choropleth vmin/vmax must be finite or NaN, got ({vmin}, {vmax})"
            ));
        }
        let geojson_str = unsafe { cstr_nonempty(geojson, "geojson") }?
            .ok_or_else(|| "geojson must be non-null and non-empty".to_string())?;
        let prop_str = unsafe { cstr_optional(value_property, "value_property") }?
            .ok_or_else(|| "value_property must be non-null".to_string())?;
        let cmap_opt = unsafe { cstr_nonempty(colormap, "colormap") }?;
        let missing_opt = unsafe { cstr_nonempty(missing_color, "missing_color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
        let parsed_missing = missing_opt
            .as_deref()
            .map(|c| parse_color_with_cycle(c, cycle).map_err(|e| e.to_string()))
            .transpose()?;

        let mut cfg = ChoroplethConfig {
            vmin: (!vmin.is_nan()).then_some(vmin),
            vmax: (!vmax.is_nan()).then_some(vmax),
            missing_color: parsed_missing,
            ..ChoroplethConfig::default()
        };
        if let Some(cm) = cmap_opt {
            cfg.colormap = cm;
        }

        apply_geojson_choropleth(ax, &geojson_str, &prop_str, &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Reproject a 2D geographic scalar raster (`nrows * ncols`, row-major) onto subplot `ax_idx`'s
/// map projection (all 51 projections) via inverse-projection scanlines and add a transparent-masked
/// raster series.
///
/// Pass `NaN` for `vmin`, `vmax`, and/or `nodata` to auto-scale / disable sentinel masking.
/// Pass `0` for `out_rows` or `out_cols` to use the default resolution (`256 x 512`).
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`colormap`, `interp`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`values`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn plotato_add_geo_raster(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    values: *const f64,
    nrows: usize,
    ncols: usize,
    lon_min: f64,
    lon_max: f64,
    lat_min: f64,
    lat_max: f64,
    colormap: *const c_char,
    vmin: f64,
    vmax: f64,
    interp: *const c_char,
    nodata: f64,
    out_rows: usize,
    out_cols: usize,
    alpha: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if vmin.is_infinite() || vmax.is_infinite() {
            return Err(format!(
                "geo_raster vmin/vmax must be finite or NaN, got ({vmin}, {vmax})"
            ));
        }
        if nodata.is_infinite() {
            return Err(format!(
                "geo_raster nodata must be finite or NaN, got {nodata}"
            ));
        }
        if !alpha.is_finite() {
            return Err(format!("geo_raster alpha must be finite, got {alpha}"));
        }
        let n = nrows
            .checked_mul(ncols)
            .ok_or_else(|| format!("geo_raster dimensions {nrows}x{ncols} overflow"))?;
        let data = unsafe { copy_f64_slice(values, n, "values") }?;
        let cmap_opt = unsafe { cstr_nonempty(colormap, "colormap") }?;
        let interp_opt = unsafe { cstr_nonempty(interp, "interp") }?;
        let parsed_interp = match interp_opt.as_deref() {
            Some(s) => RasterInterp::from_name(s)
                .ok_or_else(|| format!("unknown geo_raster interpolation `{s}`"))?,
            None => RasterInterp::Bilinear,
        };

        let mut cfg = GeoRasterConfig {
            vmin: (!vmin.is_nan()).then_some(vmin),
            vmax: (!vmax.is_nan()).then_some(vmax),
            interp: parsed_interp,
            nodata: (!nodata.is_nan()).then_some(nodata),
            out_rows: if out_rows == 0 { 256 } else { out_rows },
            out_cols: if out_cols == 0 { 512 } else { out_cols },
            alpha: alpha.clamp(0.0, 1.0) as f32,
            ..GeoRasterConfig::default()
        };
        if let Some(cm) = cmap_opt {
            cfg.colormap = cm;
        }

        let extent = GeoRasterExtent::new(lon_min, lon_max, lat_min, lat_max);
        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        apply_geo_raster(ax, &data, nrows, ncols, extent, &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add an antimeridian-safe spherical great-circle geodesic between `(lon0, lat0)`
/// and `(lon1, lat1)` to subplot `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`color`, `label`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_great_circle(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    lon0: f64,
    lat0: f64,
    lon1: f64,
    lat1: f64,
    color: *const c_char,
    linewidth: f64,
    n_arrows: usize,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !linewidth.is_finite() {
            return Err(format!(
                "great_circle linewidth must be finite, got {linewidth}"
            ));
        }
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let lbl_str = unsafe { cstr_nonempty(label, "label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
        let parsed_color = col_str
            .as_deref()
            .map(|c| parse_color_with_cycle(c, cycle).map_err(|e| e.to_string()))
            .transpose()?;

        let mut cfg = GreatCircleConfig {
            color: parsed_color,
            arrows: n_arrows,
            label: lbl_str,
            ..GreatCircleConfig::default()
        };
        if linewidth > 0.0 {
            cfg.linewidth = linewidth;
        }
        apply_great_circle(ax, lon0, lat0, lon1, lat1, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add Tissot's indicatrix spherical circles of radius `radius_km` centered at
/// `(lons[i], lats[i])` to subplot `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`color`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`lons`, `lats`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_tissot(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    lons: *const f64,
    lats: *const f64,
    n: usize,
    radius_km: f64,
    color: *const c_char,
    alpha: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let lon_vec = unsafe { copy_f64_slice(lons, n, "lons") }?;
        let lat_vec = unsafe { copy_f64_slice(lats, n, "lats") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let parsed_alpha = parse_opt_alpha(alpha, TissotConfig::default().alpha)?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
        let parsed_color = col_str
            .as_deref()
            .map(|c| parse_color_with_cycle(c, cycle).map_err(|e| e.to_string()))
            .transpose()?;

        let cfg = TissotConfig {
            facecolor: parsed_color,
            alpha: parsed_alpha,
            ..TissotConfig::default()
        };
        apply_tissot(ax, &lon_vec, &lat_vec, radius_km, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a crisp two-tone cartographic North arrow overlay at axes-fraction `(x_frac, y_frac)`
/// with size `size_frac` to subplot `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`label`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_north_arrow(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x_frac: f64,
    y_frac: f64,
    size_frac: f64,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !x_frac.is_finite() || !y_frac.is_finite() || !size_frac.is_finite() {
            return Err("north_arrow x_frac, y_frac, and size_frac must be finite".to_string());
        }
        let lbl_opt = unsafe { cstr_optional(label, "label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;

        let mut cfg = NorthArrowConfig {
            x: x_frac,
            y: y_frac,
            ..NorthArrowConfig::default()
        };
        if size_frac != 0.0 {
            cfg.size = size_frac;
        }
        if let Some(lbl) = lbl_opt {
            cfg.label = lbl;
        }
        apply_north_arrow(ax, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a latitude-aware alternating cartographic geodesic scalebar overlay anchored
/// at axes-fraction `(x_frac, y_frac)` on subplot `ax_idx`.
///
/// Pass `length_km <= 0.0` or `NaN` for automatic nice distance selection.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`units`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_geo_scalebar(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x_frac: f64,
    y_frac: f64,
    length_km: f64,
    units: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !x_frac.is_finite() || !y_frac.is_finite() || length_km.is_infinite() {
            return Err(
                "geo_scalebar x_frac/y_frac must be finite and length_km must not be infinite"
                    .to_string(),
            );
        }
        let units_opt = unsafe { cstr_nonempty(units, "units") }?;
        let unit = match units_opt.as_deref() {
            Some(u) => ScalebarUnit::from_name(u).map_err(|e| e.to_string())?,
            None => ScalebarUnit::Km,
        };
        let length = if length_km.is_nan() || length_km <= 0.0 {
            None
        } else {
            Some(length_km / unit.km_per_unit())
        };

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cfg = GeoScalebarConfig {
            x: x_frac,
            y: y_frac,
            unit,
            length,
            ..GeoScalebarConfig::default()
        };
        apply_geo_scalebar(ax, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}
