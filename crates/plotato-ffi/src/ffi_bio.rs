//! FFI biosciences, genomics, statistics, and clinical entry points.

use crate::ffi_sci_chem::parse_opt_cycle_color;
use crate::json_parse::*;
use crate::prelude::*;
use crate::*;

/// Compute two-sample Welch's t-test two-sided p-value (returns `NaN` if invalid/insufficient).
///
/// # Safety
/// - Any non-null input slice pointer (`a`, `b`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_welch_ttest_pvalue(
    a: *const f64,
    na: usize,
    b: *const f64,
    nb: usize,
) -> f64 {
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(|| -> Result<f64, String> {
        let va = unsafe { copy_f64_slice(a, na, "a") }?;
        let vb = unsafe { copy_f64_slice(b, nb, "b") }?;
        Ok(welch_ttest_pvalue(&va, &vb).unwrap_or(f64::NAN))
    })) {
        Ok(Ok(p)) => p,
        Ok(Err(err)) => {
            set_last_error(err);
            f64::NAN
        }
        Err(payload) => {
            set_last_error(panic_payload_to_string(payload));
            f64::NAN
        }
    }
}

/// Compute two-sided Mann-Whitney U (Wilcoxon rank-sum) p-value (returns `NaN` if invalid/insufficient).
///
/// # Safety
/// - Any non-null input slice pointer (`a`, `b`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_mann_whitney_u_pvalue(
    a: *const f64,
    na: usize,
    b: *const f64,
    nb: usize,
) -> f64 {
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(|| -> Result<f64, String> {
        let va = unsafe { copy_f64_slice(a, na, "a") }?;
        let vb = unsafe { copy_f64_slice(b, nb, "b") }?;
        Ok(mann_whitney_u_pvalue(&va, &vb).unwrap_or(f64::NAN))
    })) {
        Ok(Ok(p)) => p,
        Ok(Err(err)) => {
            set_last_error(err);
            f64::NAN
        }
        Err(payload) => {
            set_last_error(panic_payload_to_string(payload));
            f64::NAN
        }
    }
}

/// Add a statistical significance bracket spanning `[x1, x2]` on `ax_idx`.
/// Pass `NaN` for `y` to auto-stack above plotted data; pass `NaN` for `pvalue` to use `label`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`label`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_stat_bracket(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x1: f64,
    x2: f64,
    y: f64,
    label: *const c_char,
    pvalue: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !x1.is_finite() || !x2.is_finite() || y.is_infinite() || pvalue.is_infinite() {
            return Err(
                "stat_bracket x1/x2 must be finite and y/pvalue must not be infinite".to_string(),
            );
        }
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let mut br = match (lbl, pvalue.is_nan()) {
            (Some(s), _) => StatBracket::with_label(x1, x2, s),
            (None, false) => StatBracket::with_pvalue(x1, x2, pvalue),
            (None, true) => StatBracket::new(x1, x2),
        };
        if !y.is_nan() {
            br = br.at_y(y);
        }
        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        apply_stat_brackets(ax, &[br], &StatBracketConfig::default(), &theme);
        Ok(())
    })
}

/// Plot Kaplan-Meier survival curves for `n_groups` concatenated in `(times, events)` on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null string array pointer (`group_labels`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`times`, `events`, `group_lens`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_kaplan_meier(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    times: *const f64,
    events: *const i32,
    group_lens: *const usize,
    group_labels: *const *const c_char,
    n_groups: usize,
    show_ci: i32,
    show_censors: i32,
    show_median: i32,
    show_pvalue: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let lens =
            unsafe { copy_usize_slice(group_lens, n_groups, MAX_CATEGORICAL_CELLS, "group_lens") }?;
        let total_len: usize = lens
            .iter()
            .try_fold(0usize, |acc, &l| acc.checked_add(l))
            .ok_or_else(|| "kaplan_meier total sample count overflow".to_string())?;
        let all_t = unsafe { copy_f64_slice(times, total_len, "times") }?;
        let all_e = unsafe { copy_i32_slice(events, total_len, "events") }?;
        let lbls = unsafe { copy_cstr_array(group_labels, n_groups, "group_labels") }?;

        let mut offset = 0usize;
        let mut groups = Vec::with_capacity(n_groups);
        for (idx, &len) in lens.iter().enumerate() {
            let end = offset + len;
            let name = if lbls[idx].is_empty() {
                format!("Group {}", idx + 1)
            } else {
                lbls[idx].clone()
            };
            let ev_bool: Vec<bool> = all_e[offset..end].iter().map(|&v| v != 0).collect();
            groups.push(KmGroupInput::new(
                name,
                all_t[offset..end].to_vec(),
                ev_bool,
            ));
            offset = end;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cfg = KmConfig {
            show_ci: show_ci != 0,
            show_censors: show_censors != 0,
            show_median: show_median != 0,
            show_pvalue: show_pvalue != 0,
            ..KmConfig::default()
        };
        apply_kaplan_meier(ax, &groups, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Fit and plot 4-parameter logistic (4PL) Hill dose-response curves for `n_groups` on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null string array pointer (`group_labels`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`doses`, `responses`, `group_lens`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_dose_response(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    doses: *const f64,
    responses: *const f64,
    group_lens: *const usize,
    group_labels: *const *const c_char,
    n_groups: usize,
    show_ic50: i32,
    show_replicates: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let lens =
            unsafe { copy_usize_slice(group_lens, n_groups, MAX_CATEGORICAL_CELLS, "group_lens") }?;
        let total_len: usize = lens
            .iter()
            .try_fold(0usize, |acc, &l| acc.checked_add(l))
            .ok_or_else(|| "dose_response total sample count overflow".to_string())?;
        let all_d = unsafe { copy_f64_slice(doses, total_len, "doses") }?;
        let all_r = unsafe { copy_f64_slice(responses, total_len, "responses") }?;
        let lbls = unsafe { copy_cstr_array(group_labels, n_groups, "group_labels") }?;

        let mut offset = 0usize;
        let mut curves = Vec::with_capacity(n_groups);
        for (idx, &len) in lens.iter().enumerate() {
            let end = offset + len;
            let name = if lbls[idx].is_empty() {
                format!("Curve {}", idx + 1)
            } else {
                lbls[idx].clone()
            };
            curves.push(DoseCurveInput::new(
                name,
                all_d[offset..end].to_vec(),
                all_r[offset..end].to_vec(),
            ));
            offset = end;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cfg = DoseResponseConfig {
            show_ic50_lines: show_ic50 != 0,
            show_ic50_badge: show_ic50 != 0,
            show_replicates: show_replicates != 0,
            ..DoseResponseConfig::default()
        };
        apply_dose_response(ax, &curves, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot a GWAS Manhattan plot (`chroms`, `positions`, `pvalues`) on `ax_idx`.
/// Pass `NaN` or `<= 0.0` for thresholds to use defaults (`5e-8`, `1e-5`).
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null string array pointer (`chroms`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`positions`, `pvalues`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_manhattan(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    chroms: *const *const c_char,
    positions: *const f64,
    pvalues: *const f64,
    n: usize,
    genome_wide_p: f64,
    suggestive_p: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if genome_wide_p.is_infinite() || suggestive_p.is_infinite() {
            return Err("manhattan p-value thresholds must be finite or NaN".to_string());
        }
        if n > 0 && chroms.is_null() {
            return Err(format!("null pointer for `chroms` with length {n}"));
        }
        let chrom_strs = unsafe { copy_cstr_array(chroms, n, "chroms") }?;
        let pos_vec = unsafe { copy_f64_slice(positions, n, "positions") }?;
        let p_vec = unsafe { copy_f64_slice(pvalues, n, "pvalues") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = ManhattanConfig::default();
        if !genome_wide_p.is_nan() && genome_wide_p > 0.0 {
            cfg.genome_wide_p = genome_wide_p;
        }
        if !suggestive_p.is_nan() && suggestive_p > 0.0 {
            cfg.suggestive_p = Some(suggestive_p);
        }
        let chrom_refs: Vec<&str> = chrom_strs.iter().map(String::as_str).collect();
        apply_manhattan(ax, &chrom_refs, &pos_vec, &p_vec, None, &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Parse a Newick string and render a phylogenetic tree (`"rectangular"`, `"slanted"`,
/// or `"circular"`) onto `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`newick`, `layout`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_phylo_tree(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    newick: *const c_char,
    layout: *const c_char,
    use_branch_lengths: i32,
    show_support: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let nwk = unsafe { cstr_nonempty(newick, "newick") }?
            .ok_or_else(|| "newick must be non-null and non-empty".to_string())?;
        let layout_str = unsafe { cstr_nonempty(layout, "layout") }?
            .unwrap_or_else(|| "rectangular".to_string());
        let parsed_layout = PhyloLayoutKind::from_name(&layout_str).map_err(|e| e.to_string())?;
        let tree = parse_newick(&nwk).map_err(|e| e.to_string())?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cfg = PhyloConfig {
            layout: parsed_layout,
            use_branch_lengths: use_branch_lengths != 0,
            show_support: show_support != 0,
            ..PhyloConfig::default()
        };
        apply_phylo_tree(ax, &tree, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot a Shannon sequence logo from a row-major `(n_positions x K)` PWM onto `ax_idx`.
/// `alphabet` may be `"dna"`, `"rna"`, or `"protein"` (defaults to `"dna"`).
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`alphabet`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`pwm`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_seqlogo(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    pwm: *const f64,
    n_positions: usize,
    alphabet: *const c_char,
    sample_size: usize,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let alpha_str =
            unsafe { cstr_nonempty(alphabet, "alphabet") }?.unwrap_or_else(|| "dna".to_string());
        let seq_alpha = match alpha_str.trim().to_ascii_lowercase().as_str() {
            "dna" => SeqAlphabet::Dna,
            "rna" => SeqAlphabet::Rna,
            "protein" | "aa" | "amino" => SeqAlphabet::Protein,
            other => {
                return Err(format!(
                    "unknown seqlogo alphabet: {other} (expected 'dna', 'rna', or 'protein')"
                ));
            }
        };
        let k = seq_alpha.len();
        let total = n_positions
            .checked_mul(k)
            .ok_or_else(|| "seqlogo pwm size overflow".to_string())?;
        let pwm_vec = unsafe { copy_f64_slice(pwm, total, "pwm") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cfg = SeqLogoConfig {
            alphabet: seq_alpha,
            sample_size: (sample_size > 0).then_some(sample_size),
            ..SeqLogoConfig::default()
        };
        apply_seqlogo(ax, &pwm_vec, n_positions, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Biosciences & Clinical (remaining 12+)
// ---------------------------------------------------------------------------

/// Compute hierarchical clustering leaf order (0-based indices of length `n_rows`)
/// for a row-major `(n_rows x n_cols)` matrix `data`.
///
/// # Safety
/// - Any non-null C string pointer (`metric`, `method`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`data`) must point to readable memory covering its corresponding length/dimension count.
/// - Any non-null output pointer (`leaf_order_out`) must be valid for writes covering its declared length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_hierarchical_cluster_order(
    data: *const f64,
    n_rows: usize,
    n_cols: usize,
    metric: *const c_char,
    method: *const c_char,
    leaf_order_out: *mut usize,
) -> i32 {
    run_status(|| {
        if leaf_order_out.is_null() {
            return Err("leaf_order_out pointer is null".to_string());
        }
        let total = n_rows
            .checked_mul(n_cols)
            .ok_or_else(|| "hierarchical_cluster data size overflow".to_string())?;
        let vals = unsafe { copy_f64_slice(data, total, "data") }?;
        let metric_str =
            unsafe { cstr_nonempty(metric, "metric") }?.unwrap_or_else(|| "euclidean".to_string());
        let method_str =
            unsafe { cstr_nonempty(method, "method") }?.unwrap_or_else(|| "ward".to_string());
        let parsed_metric = DistanceMetric::from_name(&metric_str).map_err(|e| e.to_string())?;
        let parsed_method = LinkageMethod::from_name(&method_str).map_err(|e| e.to_string())?;
        let layout = hierarchical_cluster(&vals, n_rows, n_cols, parsed_metric, parsed_method)
            .map_err(|e| e.to_string())?;
        for (i, &idx) in layout.leaf_order.iter().enumerate() {
            unsafe { leaf_order_out.add(i).write_unaligned(idx) };
        }
        Ok(())
    })
}

/// Cluster rows of a row-major `(n_rows x n_cols)` matrix and render a dendrogram on `ax_idx`.
/// If `leaf_order_out` is non-NULL, writes the `n_rows` 0-based leaf indices into it.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`metric`, `method`, `orientation`, `color`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`data`) must point to readable memory covering its corresponding length/dimension count.
/// - Any non-null output pointer (`leaf_order_out`) must be valid for writes covering its declared length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_dendrogram(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    data: *const f64,
    n_rows: usize,
    n_cols: usize,
    metric: *const c_char,
    method: *const c_char,
    orientation: *const c_char,
    color: *const c_char,
    linewidth: f64,
    leaf_order_out: *mut usize,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if linewidth.is_infinite() {
            return Err("linewidth must be finite or NaN".to_string());
        }
        let total = n_rows
            .checked_mul(n_cols)
            .ok_or_else(|| "dendrogram data size overflow".to_string())?;
        let vals = unsafe { copy_f64_slice(data, total, "data") }?;
        let metric_str =
            unsafe { cstr_nonempty(metric, "metric") }?.unwrap_or_else(|| "euclidean".to_string());
        let method_str =
            unsafe { cstr_nonempty(method, "method") }?.unwrap_or_else(|| "ward".to_string());
        let orient_str = unsafe { cstr_nonempty(orientation, "orientation") }?
            .unwrap_or_else(|| "top".to_string());
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let parsed_metric = DistanceMetric::from_name(&metric_str).map_err(|e| e.to_string())?;
        let parsed_method = LinkageMethod::from_name(&method_str).map_err(|e| e.to_string())?;
        let parsed_orient =
            DendrogramOrientation::from_name(&orient_str).map_err(|e| e.to_string())?;
        let layout = hierarchical_cluster(&vals, n_rows, n_cols, parsed_metric, parsed_method)
            .map_err(|e| e.to_string())?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let lw = if linewidth.is_nan() || linewidth <= 0.0 {
            1.0
        } else {
            linewidth
        };
        apply_dendrogram(ax, &layout, parsed_orient, parsed_color, lw, &theme);
        if !leaf_order_out.is_null() {
            for (i, &idx) in layout.leaf_order.iter().enumerate() {
                unsafe { leaf_order_out.add(i).write_unaligned(idx) };
            }
        }
        Ok(())
    })
}

/// Populate a number-at-risk table aligned to `eval_times` on `ax_idx`.
/// `counts` is a row-major `(n_groups x n_times)` array. `colors` may be `NULL`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null string array pointer (`group_names`, `colors`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`eval_times`, `counts`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_risk_table(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    group_names: *const *const c_char,
    n_groups: usize,
    eval_times: *const f64,
    n_times: usize,
    counts: *const usize,
    colors: *const *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if n_groups > 0 && group_names.is_null() {
            return Err("null pointer for `group_names`".to_string());
        }
        let names = unsafe { copy_cstr_array(group_names, n_groups, "group_names") }?;
        let times = unsafe { copy_f64_slice(eval_times, n_times, "eval_times") }?;
        let total = n_groups
            .checked_mul(n_times)
            .ok_or_else(|| "risk_table counts size overflow".to_string())?;
        let flat_counts =
            unsafe { copy_usize_slice(counts, total, MAX_CATEGORICAL_CELLS, "counts") }?;
        let counts_2d: Vec<Vec<usize>> = if n_times == 0 {
            vec![Vec::new(); n_groups]
        } else {
            flat_counts
                .chunks_exact(n_times)
                .map(|r| r.to_vec())
                .collect()
        };

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
        let parsed_colors: Vec<Color> = if colors.is_null() {
            (0..n_groups).map(|i| cycle.color_at(i)).collect()
        } else {
            let col_strs = unsafe { copy_cstr_array(colors, n_groups, "colors") }?;
            let mut out = Vec::with_capacity(n_groups);
            for (i, s) in col_strs.into_iter().enumerate() {
                if s.is_empty() {
                    out.push(cycle.color_at(i));
                } else {
                    out.push(parse_color_with_cycle(&s, cycle).map_err(|e| e.to_string())?);
                }
            }
            out
        };
        apply_risk_table(ax, &names, &times, &counts_2d, &parsed_colors, &theme);
        Ok(())
    })
}

/// Plot a mirrored two-trait GWAS Miami plot on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`top_label`, `bottom_label`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null string array pointer (`chroms_top`, `labels_top`, `chroms_bottom`, `labels_bottom`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`pos_top`, `p_top`, `pos_bottom`, `p_bottom`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn plotato_add_miami(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    chroms_top: *const *const c_char,
    pos_top: *const f64,
    p_top: *const f64,
    labels_top: *const *const c_char,
    n_top: usize,
    chroms_bottom: *const *const c_char,
    pos_bottom: *const f64,
    p_bottom: *const f64,
    labels_bottom: *const *const c_char,
    n_bottom: usize,
    genome_wide_p: f64,
    suggestive_p: f64,
    top_label: *const c_char,
    bottom_label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if genome_wide_p.is_infinite() || suggestive_p.is_infinite() {
            return Err("miami p-value thresholds must be finite or NaN".to_string());
        }
        if n_top > 0 && chroms_top.is_null() {
            return Err(format!("null pointer for `chroms_top` with length {n_top}"));
        }
        if n_bottom > 0 && chroms_bottom.is_null() {
            return Err(format!(
                "null pointer for `chroms_bottom` with length {n_bottom}"
            ));
        }
        let ct = unsafe { copy_cstr_array(chroms_top, n_top, "chroms_top") }?;
        let pt = unsafe { copy_f64_slice(pos_top, n_top, "pos_top") }?;
        let pvt = unsafe { copy_f64_slice(p_top, n_top, "p_top") }?;
        let lt_owned = if labels_top.is_null() {
            None
        } else {
            Some(unsafe { copy_cstr_array(labels_top, n_top, "labels_top") }?)
        };
        let cb = unsafe { copy_cstr_array(chroms_bottom, n_bottom, "chroms_bottom") }?;
        let pb = unsafe { copy_f64_slice(pos_bottom, n_bottom, "pos_bottom") }?;
        let pvb = unsafe { copy_f64_slice(p_bottom, n_bottom, "p_bottom") }?;
        let lb_owned = if labels_bottom.is_null() {
            None
        } else {
            Some(unsafe { copy_cstr_array(labels_bottom, n_bottom, "labels_bottom") }?)
        };
        let top_lbl = unsafe { cstr_nonempty(top_label, "top_label") }?;
        let bot_lbl = unsafe { cstr_nonempty(bottom_label, "bottom_label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = MiamiConfig {
            top_label: top_lbl,
            bottom_label: bot_lbl,
            ..MiamiConfig::default()
        };
        if !genome_wide_p.is_nan() && genome_wide_p > 0.0 {
            cfg.base.genome_wide_p = genome_wide_p;
        }
        if !suggestive_p.is_nan() && suggestive_p > 0.0 {
            cfg.base.suggestive_p = Some(suggestive_p);
        }
        let ct_refs: Vec<&str> = ct.iter().map(String::as_str).collect();
        let cb_refs: Vec<&str> = cb.iter().map(String::as_str).collect();
        let lt_refs: Option<Vec<&str>> = lt_owned
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());
        let lb_refs: Option<Vec<&str>> = lb_owned
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());

        apply_miami(
            ax,
            &ct_refs,
            &pt,
            &pvt,
            lt_refs.as_deref(),
            &cb_refs,
            &pb,
            &pvb,
            lb_refs.as_deref(),
            &cfg,
            &theme,
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot an scRNA-seq marker dot plot on `ax_idx`.
/// `pct_expressed` and `mean_expr` are row-major `(n_groups x n_genes)` arrays.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`cmap`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null string array pointer (`groups`, `genes`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`pct_expressed`, `mean_expr`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn plotato_add_scrna_dotplot(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    groups: *const *const c_char,
    n_groups: usize,
    genes: *const *const c_char,
    n_genes: usize,
    pct_expressed: *const f64,
    mean_expr: *const f64,
    cmap: *const c_char,
    vmin: f64,
    vmax: f64,
    min_dot_size: f64,
    max_dot_size: f64,
    show_grid: i32,
    gene_label_rotation: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if vmin.is_infinite()
            || vmax.is_infinite()
            || min_dot_size.is_infinite()
            || max_dot_size.is_infinite()
            || gene_label_rotation.is_infinite()
        {
            return Err("scrna_dotplot numeric options must be finite or NaN".to_string());
        }
        if n_groups > 0 && groups.is_null() {
            return Err("null pointer for `groups`".to_string());
        }
        if n_genes > 0 && genes.is_null() {
            return Err("null pointer for `genes`".to_string());
        }
        let g_strs = unsafe { copy_cstr_array(groups, n_groups, "groups") }?;
        let gene_strs = unsafe { copy_cstr_array(genes, n_genes, "genes") }?;
        let total = n_groups
            .checked_mul(n_genes)
            .ok_or_else(|| "scrna_dotplot matrix size overflow".to_string())?;
        let pct = unsafe { copy_f64_slice(pct_expressed, total, "pct_expressed") }?;
        let expr = unsafe { copy_f64_slice(mean_expr, total, "mean_expr") }?;
        let cmap_str = unsafe { cstr_nonempty(cmap, "cmap") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = ScRnaDotPlotConfig {
            vmin: (!vmin.is_nan()).then_some(vmin),
            vmax: (!vmax.is_nan()).then_some(vmax),
            show_grid: show_grid != 0,
            ..ScRnaDotPlotConfig::default()
        };
        if let Some(c) = cmap_str {
            cfg.colormap = c;
        }
        if !min_dot_size.is_nan() && min_dot_size >= 0.0 {
            cfg.min_dot_size = min_dot_size;
        }
        if !max_dot_size.is_nan() && max_dot_size > 0.0 {
            cfg.max_dot_size = max_dot_size;
        }
        if !gene_label_rotation.is_nan() {
            cfg.gene_label_rotation = gene_label_rotation;
        }
        let g_refs: Vec<&str> = g_strs.iter().map(String::as_str).collect();
        let gene_refs: Vec<&str> = gene_strs.iter().map(String::as_str).collect();
        apply_scrna_dotplot(ax, &g_refs, &gene_refs, &pct, &expr, &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

fn parse_upset_sort(s: Option<String>) -> Result<UpSetSortBy, String> {
    match s
        .as_deref()
        .unwrap_or("frequency")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "frequency" | "freq" | "count" => Ok(UpSetSortBy::Frequency),
        "degree" | "degree_asc" => Ok(UpSetSortBy::Degree),
        "degree_desc" | "degreedesc" => Ok(UpSetSortBy::DegreeDesc),
        other => Err(format!(
            "invalid upset sort_by {other:?}; expected 'frequency', 'degree', or 'degree_desc'"
        )),
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn add_upset_panel_impl(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    set_names: *const *const c_char,
    n_sets: usize,
    masks: *const u64,
    n_items: usize,
    sort_by: *const c_char,
    min_count: usize,
    max_intersections: usize,
    show_counts: i32,
    panel: u8,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if n_sets > 0 && set_names.is_null() {
            return Err("null pointer for `set_names`".to_string());
        }
        let names = unsafe { copy_cstr_array(set_names, n_sets, "set_names") }?;
        let mask_vec = unsafe { copy_u64_slice(masks, n_items, "masks") }?;
        let sort_str = unsafe { cstr_nonempty(sort_by, "sort_by") }?;
        let cfg = UpSetConfig {
            sort_by: parse_upset_sort(sort_str)?,
            min_count: min_count.max(1),
            max_intersections: (max_intersections > 0).then_some(max_intersections),
            show_counts: show_counts != 0,
            ..UpSetConfig::default()
        };
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let data =
            compute_upset_intersections(&name_refs, &mask_vec, &cfg).map_err(|e| e.to_string())?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        match panel {
            0 => apply_upset_bars(ax, &data, &cfg, &theme),
            1 => apply_upset_matrix(ax, &data, &cfg, &theme),
            _ => apply_upset_set_sizes(ax, &data, &cfg, &theme),
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot the intersection-size bar panel of an UpSet diagram on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`sort_by`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null string array pointer (`set_names`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`masks`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_upset_bars(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    set_names: *const *const c_char,
    n_sets: usize,
    masks: *const u64,
    n_items: usize,
    sort_by: *const c_char,
    min_count: usize,
    max_intersections: usize,
    show_counts: i32,
) -> i32 {
    unsafe {
        add_upset_panel_impl(
            fig,
            ax_idx,
            set_names,
            n_sets,
            masks,
            n_items,
            sort_by,
            min_count,
            max_intersections,
            show_counts,
            0,
        )
    }
}

/// Plot the membership dot-matrix panel of an UpSet diagram on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`sort_by`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null string array pointer (`set_names`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`masks`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_upset_matrix(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    set_names: *const *const c_char,
    n_sets: usize,
    masks: *const u64,
    n_items: usize,
    sort_by: *const c_char,
    min_count: usize,
    max_intersections: usize,
    show_counts: i32,
) -> i32 {
    unsafe {
        add_upset_panel_impl(
            fig,
            ax_idx,
            set_names,
            n_sets,
            masks,
            n_items,
            sort_by,
            min_count,
            max_intersections,
            show_counts,
            1,
        )
    }
}

/// Plot the horizontal per-set totals panel of an UpSet diagram on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`sort_by`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null string array pointer (`set_names`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`masks`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_upset_set_sizes(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    set_names: *const *const c_char,
    n_sets: usize,
    masks: *const u64,
    n_items: usize,
    sort_by: *const c_char,
    min_count: usize,
    max_intersections: usize,
    show_counts: i32,
) -> i32 {
    unsafe {
        add_upset_panel_impl(
            fig,
            ax_idx,
            set_names,
            n_sets,
            masks,
            n_items,
            sort_by,
            min_count,
            max_intersections,
            show_counts,
            2,
        )
    }
}

/// Populate all three UpSet panels across `(ax_bars, ax_matrix, ax_set_sizes)` in one call.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`sort_by`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null string array pointer (`set_names`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`masks`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn plotato_add_upset(
    fig: *mut PlotatoFigure,
    ax_bars: u32,
    ax_matrix: u32,
    ax_set_sizes: u32,
    set_names: *const *const c_char,
    n_sets: usize,
    masks: *const u64,
    n_items: usize,
    sort_by: *const c_char,
    min_count: usize,
    max_intersections: usize,
    show_counts: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if n_sets > 0 && set_names.is_null() {
            return Err("null pointer for `set_names`".to_string());
        }
        let names = unsafe { copy_cstr_array(set_names, n_sets, "set_names") }?;
        let mask_vec = unsafe { copy_u64_slice(masks, n_items, "masks") }?;
        let sort_str = unsafe { cstr_nonempty(sort_by, "sort_by") }?;
        let cfg = UpSetConfig {
            sort_by: parse_upset_sort(sort_str)?,
            min_count: min_count.max(1),
            max_intersections: (max_intersections > 0).then_some(max_intersections),
            show_counts: show_counts != 0,
            ..UpSetConfig::default()
        };
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let data =
            compute_upset_intersections(&name_refs, &mask_vec, &cfg).map_err(|e| e.to_string())?;

        let theme = fig.spec.effective_theme();
        let ax_b = fig
            .spec
            .axes_mut(ax_bars as usize)
            .ok_or_else(|| format!("unknown axes index {ax_bars}"))?;
        apply_upset_bars(ax_b, &data, &cfg, &theme).map_err(|e| e.to_string())?;

        let ax_m = fig
            .spec
            .axes_mut(ax_matrix as usize)
            .ok_or_else(|| format!("unknown axes index {ax_matrix}"))?;
        apply_upset_matrix(ax_m, &data, &cfg, &theme).map_err(|e| e.to_string())?;

        let ax_s = fig
            .spec
            .axes_mut(ax_set_sizes as usize)
            .ok_or_else(|| format!("unknown axes index {ax_set_sizes}"))?;
        apply_upset_set_sizes(ax_s, &data, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot a gene structure / Sashimi exon-intron track from a JSON specification on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`spec_json`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_gene_track(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    spec_json: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let raw = unsafe { cstr_nonempty(spec_json, "spec_json") }?
            .ok_or_else(|| "spec_json must be non-null and non-empty".to_string())?;
        let root = mini_json::parse(&raw)?;

        let name = root
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("Gene")
            .to_string();
        let strand = match root.get("strand").and_then(|v| v.as_str()) {
            Some(s) => Strand::from_name(s).map_err(|e| e.to_string())?,
            None => Strand::Plus,
        };
        let exons_arr = root
            .get("exons")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "gene_track JSON missing `exons` array".to_string())?;
        let mut exons = Vec::with_capacity(exons_arr.len());
        for ev in exons_arr {
            let start = ev
                .get("start")
                .and_then(|v| v.as_f64())
                .ok_or_else(|| "gene_track exon missing `start`".to_string())?;
            let end = ev
                .get("end")
                .and_then(|v| v.as_f64())
                .ok_or_else(|| "gene_track exon missing `end`".to_string())?;
            let kind = match ev.get("kind").and_then(|v| v.as_str()) {
                Some(k) if k.trim().eq_ignore_ascii_case("utr") => ExonKind::Utr,
                _ => ExonKind::Cds,
            };
            exons.push(Exon { start, end, kind });
        }
        let gene = GeneModel {
            name,
            strand,
            exons,
        };

        let coverage = match root.get("coverage") {
            Some(cv) if !cv.is_null() => {
                let pos_arr = cv
                    .get("positions")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| "gene_track coverage missing `positions`".to_string())?;
                let dep_arr = cv
                    .get("depth")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| "gene_track coverage missing `depth`".to_string())?;
                let mut positions = Vec::with_capacity(pos_arr.len());
                for v in pos_arr {
                    positions.push(
                        v.as_f64()
                            .ok_or_else(|| "coverage position must be numeric".to_string())?,
                    );
                }
                let mut depth = Vec::with_capacity(dep_arr.len());
                for v in dep_arr {
                    depth.push(
                        v.as_f64()
                            .ok_or_else(|| "coverage depth must be numeric".to_string())?,
                    );
                }
                Some(CoverageTrack { positions, depth })
            }
            _ => None,
        };

        let mut junctions = Vec::new();
        if let Some(j_arr) = root.get("junctions").and_then(|v| v.as_array()) {
            for jv in j_arr {
                let start = jv
                    .get("start")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| "gene_track junction missing `start`".to_string())?;
                let end = jv
                    .get("end")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| "gene_track junction missing `end`".to_string())?;
                let count = jv
                    .get("count")
                    .and_then(|v| v.as_usize())
                    .ok_or_else(|| "gene_track junction missing `count`".to_string())?;
                let label = jv
                    .get("label")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                junctions.push(SpliceJunction {
                    start,
                    end,
                    count,
                    label,
                });
            }
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = GeneTrackConfig {
            exon_color: json_opt_color(root.get("exon_color"), ax, &theme)?,
            utr_color: json_opt_color(root.get("utr_color"), ax, &theme)?,
            intron_color: json_opt_color(root.get("intron_color"), ax, &theme)?,
            coverage_color: json_opt_color(root.get("coverage_color"), ax, &theme)?,
            junction_color: json_opt_color(root.get("junction_color"), ax, &theme)?,
            ..GeneTrackConfig::default()
        };
        if let Some(m) = root.get("min_junction_reads").and_then(|v| v.as_usize()) {
            cfg.min_junction_reads = m;
        }
        if let Some(b) = root.get("show_junction_labels").and_then(|v| v.as_bool()) {
            cfg.show_junction_labels = b;
        }
        if let Some(b) = root.get("show_gene_name").and_then(|v| v.as_bool()) {
            cfg.show_gene_name = b;
        }

        apply_gene_track(ax, &gene, coverage.as_ref(), &junctions, &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

mod extra;
pub use extra::*;
