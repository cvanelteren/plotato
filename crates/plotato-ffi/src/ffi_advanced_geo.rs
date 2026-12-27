//! FFI specialized statistical/network/dynamical plots and geographic layers.

use crate::prelude::*;
use crate::*;

/// Add a squarified treemap with `len` items to subplot `axes_id`.
///
/// `labels` may be `NULL` to omit text labels, or an array of `len` optional UTF-8 strings.
/// Pass `pad < 0.0` for the default inter-tile gap (`0.015`). Pass non-zero `show_values`
/// to display formatted values inside tiles. Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null string array pointer (`labels`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`values`) must point to readable memory covering its corresponding length/dimension count.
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
        let fig = unsafe { with_fig_mut(fig) }?;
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
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null string array pointer (`sources`, `targets`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`values`) must point to readable memory covering its corresponding length/dimension count.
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
        let fig = unsafe { with_fig_mut(fig) }?;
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
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`cmap`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`x`, `y`, `u`, `v`) must point to readable memory covering its corresponding length/dimension count.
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
        let fig = unsafe { with_fig_mut(fig) }?;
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
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null string array pointer (`labels`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`log2fc`, `pvalues`) must point to readable memory covering its corresponding length/dimension count.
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
        let fig = unsafe { with_fig_mut(fig) }?;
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
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null string array pointer (`labels`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`estimates`, `ci_low`, `ci_high`, `weights`) must point to readable memory covering its corresponding length/dimension count.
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
        let fig = unsafe { with_fig_mut(fig) }?;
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
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null input slice pointer (`samples`) must point to readable memory covering its corresponding length/dimension count.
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
        let fig = unsafe { with_fig_mut(fig) }?;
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
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null input slice pointer (`m1`, `m2`) must point to readable memory covering its corresponding length/dimension count.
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
        let fig = unsafe { with_fig_mut(fig) }?;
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
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null string array pointer (`labels`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`matrix`) must point to readable memory covering its corresponding length/dimension count.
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
        let fig = unsafe { with_fig_mut(fig) }?;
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
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null string array pointer (`columns`, `group_labels`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`rows_flat`, `group_ids`) must point to readable memory covering its corresponding length/dimension count.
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
        let fig = unsafe { with_fig_mut(fig) }?;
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

mod extra;
pub use extra::*;
