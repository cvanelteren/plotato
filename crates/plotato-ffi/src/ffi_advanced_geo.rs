//! FFI specialized statistical/network/dynamical plots and geographic layers.

use crate::prelude::*;
use crate::*;

/// Add a squarified treemap with `len` items to subplot `axes_id`.
///
/// `labels` may be `NULL` to omit text labels, or an array of `len` optional UTF-8 strings.
/// Pass `pad < 0.0` for the default inter-tile gap (`0.015`). Pass non-zero `show_values`
/// to display formatted values inside tiles. Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_treemap(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    labels: *const *const c_char,
    values: *const f64,
    len: usize,
    pad: f64,
    show_values: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !pad.is_finite() {
            return Err(format!("treemap pad must be finite, got {pad}"));
        }
        let vals = unsafe { copy_f64_slice(values, len, "values") }?;
        let lbl_owned = if labels.is_null() {
            Vec::new()
        } else {
            unsafe { copy_cstr_array(labels, len, "labels") }?
        };
        let lbl_refs: Vec<&str> = lbl_owned.iter().map(String::as_str).collect();

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let mut cfg = TreemapConfig {
            show_values: show_values != 0,
            ..TreemapConfig::default()
        };
        if pad >= 0.0 {
            cfg.pad = pad;
        }
        apply_treemap(ax, &lbl_refs, &vals, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a layered Sankey diagram with `len` directed edges `(sources[i], targets[i], values[i])`
/// to subplot `axes_id`.
///
/// Pass `node_width <= 0.0`, `node_pad < 0.0`, or `flow_alpha <= 0.0` to use defaults.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_sankey(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    sources: *const *const c_char,
    targets: *const *const c_char,
    values: *const f64,
    len: usize,
    node_width: f64,
    node_pad: f64,
    flow_alpha: f64,
    show_values: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !node_width.is_finite() || !node_pad.is_finite() || !flow_alpha.is_finite() {
            return Err("sankey numeric parameters must be finite".to_string());
        }
        if sources.is_null() || targets.is_null() {
            return Err("sankey `sources` and `targets` pointers must be non-null".to_string());
        }
        let srcs = unsafe { copy_cstr_array(sources, len, "sources") }?;
        let dsts = unsafe { copy_cstr_array(targets, len, "targets") }?;
        if srcs.iter().any(|s| s.is_empty()) || dsts.iter().any(|s| s.is_empty()) {
            return Err("sankey source and target node names must be non-empty".to_string());
        }
        let vals = unsafe { copy_f64_slice(values, len, "values") }?;

        let flows: Vec<SankeyFlow> = srcs
            .into_iter()
            .zip(dsts)
            .zip(vals)
            .map(|((s, t), v)| SankeyFlow::new(s, t, v))
            .collect();

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let mut cfg = SankeyConfig {
            show_values: show_values != 0,
            ..SankeyConfig::default()
        };
        if node_width > 0.0 {
            cfg.node_width = node_width;
        }
        if node_pad >= 0.0 {
            cfg.node_pad = node_pad;
        }
        if flow_alpha > 0.0 {
            cfg.flow_alpha = (flow_alpha as f32).clamp(0.0, 1.0);
        }
        apply_sankey(ax, &flows, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a curved quiver vector field (RK4 streamline arrows) to subplot `axes_id`.
///
/// `x` has length `nx`, `y` has length `ny`, and row-major `u` and `v` each have `ny * nx`
/// entries. Pass `density <= 0.0` for default (`1.2`). `cmap` may be `NULL` or empty.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_curved_quiver(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    x: *const f64,
    nx: usize,
    y: *const f64,
    ny: usize,
    u: *const f64,
    v: *const f64,
    density: f64,
    cmap: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !density.is_finite() {
            return Err(format!(
                "curved_quiver density must be finite, got {density}"
            ));
        }
        let total = ny
            .checked_mul(nx)
            .ok_or_else(|| format!("curved_quiver grid dimensions overflow: {ny}x{nx}"))?;
        let xg = unsafe { copy_f64_slice(x, nx, "x") }?;
        let yg = unsafe { copy_f64_slice(y, ny, "y") }?;
        let u_grid = unsafe { copy_f64_slice(u, total, "u") }?;
        let v_grid = unsafe { copy_f64_slice(v, total, "v") }?;
        let cmap_opt = unsafe { cstr_nonempty(cmap, "cmap") }?;
        if let Some(ref cm) = cmap_opt {
            fig.spec.validate_colormap(cm).map_err(|e| e.to_string())?;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let mut cfg = CurvedQuiverConfig {
            colormap: cmap_opt,
            ..CurvedQuiverConfig::default()
        };
        if density > 0.0 {
            cfg.density = density;
        }
        apply_curved_quiver(ax, &xg, &yg, &u_grid, &v_grid, &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a differential-expression volcano plot (`log2fc` vs `-log10(pvalues)`) to subplot `axes_id`.
///
/// `labels` may be `NULL` to omit gene/feature callouts, or an array of `len` optional UTF-8 strings.
/// Pass `fc_thresh < 0.0` for default (`1.0`); pass `p_thresh <= 0.0` for default (`0.05`).
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_volcano(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    log2fc: *const f64,
    pvalues: *const f64,
    labels: *const *const c_char,
    len: usize,
    fc_thresh: f64,
    p_thresh: f64,
    top_n_labels: usize,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !fc_thresh.is_finite() || !p_thresh.is_finite() {
            return Err("volcano thresholds must be finite".to_string());
        }
        let fcs = unsafe { copy_f64_slice(log2fc, len, "log2fc") }?;
        let pvals = unsafe { copy_f64_slice(pvalues, len, "pvalues") }?;
        let lbl_owned = if labels.is_null() {
            None
        } else {
            Some(unsafe { copy_cstr_array(labels, len, "labels") }?)
        };
        let lbl_refs: Option<Vec<&str>> = lbl_owned
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let cfg = VolcanoConfig {
            fc_thresh: if fc_thresh >= 0.0 { fc_thresh } else { 1.0 },
            p_thresh: if p_thresh > 0.0 { p_thresh } else { 0.05 },
            top_n_labels,
            ..VolcanoConfig::default()
        };
        apply_volcano(ax, &fcs, &pvals, lbl_refs.as_deref(), &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a meta-analysis / effect-size forest plot with `len` entries to subplot `axes_id`.
///
/// `labels` may be `NULL` for automatic `"Study 1"`, ... labels. `weights` may be `NULL`
/// for automatic inverse-variance marker scaling. Pass non-zero `show_pooled` to append an
/// automatic fixed-effect pooled summary diamond at the bottom.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_forest(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    labels: *const *const c_char,
    estimates: *const f64,
    ci_low: *const f64,
    ci_high: *const f64,
    weights: *const f64,
    len: usize,
    null_value: f64,
    show_pooled: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !null_value.is_finite() {
            return Err(format!(
                "forest null_value must be finite, got {null_value}"
            ));
        }
        let ests = unsafe { copy_f64_slice(estimates, len, "estimates") }?;
        let lows = unsafe { copy_f64_slice(ci_low, len, "ci_low") }?;
        let highs = unsafe { copy_f64_slice(ci_high, len, "ci_high") }?;
        let wts = if weights.is_null() {
            None
        } else {
            Some(unsafe { copy_f64_slice(weights, len, "weights") }?)
        };
        let lbls = if labels.is_null() {
            (0..len).map(|i| format!("Study {}", i + 1)).collect()
        } else {
            unsafe { copy_cstr_array(labels, len, "labels") }?
        };

        let entries: Vec<ForestEntry> = (0..len)
            .map(|i| {
                let mut e = ForestEntry::new(lbls[i].clone(), ests[i], lows[i], highs[i]);
                if let Some(ref wv) = wts
                    && wv[i].is_finite()
                    && wv[i] > 0.0
                {
                    e.weight = Some(wv[i]);
                }
                e
            })
            .collect();

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let cfg = ForestConfig {
            null_value,
            show_pooled: show_pooled != 0,
            ..ForestConfig::default()
        };
        apply_forest(ax, &entries, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a Normal Q-Q plot for `len` samples to subplot `axes_id`.
///
/// Pass non-zero `show_ci` to draw the pointwise normal confidence envelope.
/// Pass `ci_level <= 0.0` for default (`0.95`).
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_qqplot(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    samples: *const f64,
    len: usize,
    show_ci: i32,
    ci_level: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !ci_level.is_finite() {
            return Err(format!("qqplot ci_level must be finite, got {ci_level}"));
        }
        let vals = unsafe { copy_f64_slice(samples, len, "samples") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let cfg = QqPlotConfig {
            show_ci: show_ci != 0,
            ci_level: if ci_level > 0.0 { ci_level } else { 0.95 },
            ..QqPlotConfig::default()
        };
        apply_qqplot(ax, &vals, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a Bland-Altman method-comparison plot for paired arrays `m1` and `m2` of length `len`
/// to subplot `axes_id`.
///
/// Pass `loa_sd <= 0.0` for default (`1.96`). Pass non-zero `show_band` to shade the LOA region.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_bland_altman(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    m1: *const f64,
    m2: *const f64,
    len: usize,
    loa_sd: f64,
    show_band: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !loa_sd.is_finite() {
            return Err(format!("bland_altman loa_sd must be finite, got {loa_sd}"));
        }
        let v1 = unsafe { copy_f64_slice(m1, len, "m1") }?;
        let v2 = unsafe { copy_f64_slice(m2, len, "m2") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let cfg = BlandAltmanConfig {
            loa_sd: if loa_sd > 0.0 { loa_sd } else { 1.96 },
            show_band: show_band != 0,
            ..BlandAltmanConfig::default()
        };
        apply_bland_altman(ax, &v1, &v2, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a native circular chord diagram for a row-major `n * n` flow `matrix` to subplot `axes_id`.
///
/// `labels` may be `NULL` (defaults to `"N0"`, `"N1"`, ...), or an array of `n` optional UTF-8 strings.
/// Pass `gap_deg < 0.0` for default (`1.2`) and `alpha <= 0.0` for default (`0.52`).
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_chord(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    matrix: *const f64,
    n: usize,
    labels: *const *const c_char,
    gap_deg: f64,
    alpha: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !gap_deg.is_finite() {
            return Err(format!("chord gap_deg must be finite, got {gap_deg}"));
        }
        if !alpha.is_finite() {
            return Err(format!("chord alpha must be finite, got {alpha}"));
        }
        let total = n
            .checked_mul(n)
            .ok_or_else(|| format!("chord matrix dimensions overflow: {n}x{n}"))?;
        let mat = unsafe { copy_f64_slice(matrix, total, "matrix") }?;
        let lbl_owned = if labels.is_null() {
            Vec::new()
        } else {
            unsafe { copy_cstr_array(labels, n, "labels") }?
        };
        let lbl_refs: Vec<&str> = lbl_owned.iter().map(String::as_str).collect();

        let mut cfg = ChordConfig::default();
        if gap_deg >= 0.0 {
            cfg.gap_deg = gap_deg;
        }
        if alpha > 0.0 {
            cfg.alpha = (alpha as f32).clamp(0.0, 1.0);
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_chord(ax, &mat, n, &lbl_refs, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a native parallel coordinates plot to subplot `axes_id`.
///
/// `columns` is an array of `n_cols` UTF-8 column names (`n_cols >= 2`).
/// `rows_flat` is a row-major `n_rows * n_cols` matrix of observation values.
/// `group_ids` may be `NULL` (all rows belong to group `0`), or an array of `n_rows` group indices.
/// `group_labels` may be `NULL` (no legend labels), or an array of `n_groups` UTF-8 strings.
/// Pass `normalize != 0` to normalize each column to `[0, 1]`; pass `curved != 0` for smooth
/// cubic Catmull-Rom curves. Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_parallel_coords(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    columns: *const *const c_char,
    n_cols: usize,
    rows_flat: *const f64,
    n_rows: usize,
    group_ids: *const usize,
    group_labels: *const *const c_char,
    n_groups: usize,
    normalize: i32,
    curved: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if n_cols < 2 {
            return Err(format!(
                "parallel_coords requires at least 2 columns, got {n_cols}"
            ));
        }
        if columns.is_null() {
            return Err("parallel_coords `columns` pointer is null".to_string());
        }
        let col_owned = unsafe { copy_cstr_array(columns, n_cols, "columns") }?;
        let col_refs: Vec<&str> = col_owned.iter().map(String::as_str).collect();

        let total = n_rows.checked_mul(n_cols).ok_or_else(|| {
            format!("parallel_coords matrix dimensions overflow: {n_rows}x{n_cols}")
        })?;
        let flat = unsafe { copy_f64_slice(rows_flat, total, "rows_flat") }?;
        let row_slices: Vec<&[f64]> = (0..n_rows)
            .map(|r| &flat[r * n_cols..(r + 1) * n_cols])
            .collect();

        let gids = if group_ids.is_null() {
            Vec::new()
        } else {
            unsafe { copy_usize_slice(group_ids, n_rows, MAX_F64_SLICE_LEN, "group_ids") }?
        };
        let glbl_owned = if group_labels.is_null() || n_groups == 0 {
            Vec::new()
        } else {
            unsafe { copy_cstr_array(group_labels, n_groups, "group_labels") }?
        };
        let glbl_refs: Vec<&str> = glbl_owned.iter().map(String::as_str).collect();

        let cfg = ParallelCoordsConfig {
            normalize: normalize != 0,
            curved: curved != 0,
            ..ParallelCoordsConfig::default()
        };

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_parallel_coords(ax, &col_refs, &row_slices, &gids, &glbl_refs, &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a native radar / spider chart to subplot `axes_id`.
///
/// `axes_labels` may be `NULL` (defaults to `"V0"`, `"V1"`, ...) or an array of `n_axes` (`>= 3`)
/// UTF-8 labels. `series_labels` may be `NULL` or an array of `n_series` UTF-8 labels.
/// `series_flat` is a row-major `n_series * n_axes` array of values.
/// Pass `n_rings == 0` for default (`4`), `circular != 0` for circular grid rings,
/// `fill_alpha < 0.0` for default (`0.24`), and `fill_alpha == 0.0` for outline-only series.
/// Returns `0` on success, `-1` on error.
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_basemap(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    preset: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
