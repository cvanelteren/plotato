use crate::ffi_sci_chem::parse_opt_cycle_color;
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
