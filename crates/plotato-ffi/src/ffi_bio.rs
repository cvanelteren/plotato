//! FFI biosciences, genomics, statistics, and clinical entry points.

use crate::ffi_sci_chem::parse_opt_cycle_color;
use crate::json_parse::*;
use crate::prelude::*;
use crate::*;

/// Compute two-sample Welch's t-test two-sided p-value (returns `NaN` if invalid/insufficient).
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_gene_track(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    spec_json: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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

/// Plot an oncology RECIST waterfall chart of best tumor-size change on `ax_idx`.
/// `responses` may be `NULL` (auto-inferred from `change_pct`) or an array of `n` strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_waterfall(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    patient_ids: *const *const c_char,
    change_pct: *const f64,
    responses: *const *const c_char,
    n: usize,
    sort_descending: i32,
    pd_threshold: f64,
    pr_threshold: f64,
    show_thresholds: i32,
    show_legend: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if pd_threshold.is_infinite() || pr_threshold.is_infinite() {
            return Err("waterfall thresholds must be finite or NaN".to_string());
        }
        if n > 0 && patient_ids.is_null() {
            return Err("null pointer for `patient_ids`".to_string());
        }
        let ids = unsafe { copy_cstr_array(patient_ids, n, "patient_ids") }?;
        let pcts = unsafe { copy_f64_slice(change_pct, n, "change_pct") }?;
        let resp_strs = if responses.is_null() {
            vec![String::new(); n]
        } else {
            unsafe { copy_cstr_array(responses, n, "responses") }?
        };
        let mut entries = Vec::with_capacity(n);
        for i in 0..n {
            let response = if resp_strs[i].trim().is_empty() {
                None
            } else {
                Some(RecistResponse::from_name(&resp_strs[i]).map_err(|e| e.to_string())?)
            };
            entries.push(WaterfallEntry {
                patient_id: ids[i].clone(),
                change_pct: pcts[i],
                response,
            });
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = WaterfallConfig {
            sort_descending: sort_descending != 0,
            show_thresholds: show_thresholds != 0,
            show_legend: show_legend != 0,
            ..WaterfallConfig::default()
        };
        if !pd_threshold.is_nan() {
            cfg.pd_threshold = pd_threshold;
        }
        if !pr_threshold.is_nan() {
            cfg.pr_threshold = pr_threshold;
        }
        apply_waterfall(ax, &entries, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot a clinical swimmer lane timeline from a JSON specification on `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_swimmer(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    spec_json: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let raw = unsafe { cstr_nonempty(spec_json, "spec_json") }?
            .ok_or_else(|| "spec_json must be non-null and non-empty".to_string())?;
        let root = mini_json::parse(&raw)?;
        let p_arr = root
            .get("patients")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "swimmer JSON missing `patients` array".to_string())?;

        let mut patients = Vec::with_capacity(p_arr.len());
        for pv in p_arr {
            let patient_id = pv
                .get("patient_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "swimmer patient missing `patient_id`".to_string())?
                .to_string();
            let start_time = pv.get("start_time").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let duration = pv
                .get("duration")
                .and_then(|v| v.as_f64())
                .ok_or_else(|| "swimmer patient missing numeric `duration`".to_string())?;
            let cohort = pv
                .get("cohort")
                .and_then(|v| v.as_str())
                .unwrap_or("Cohort")
                .to_string();
            let ongoing = pv.get("ongoing").and_then(|v| v.as_bool()).unwrap_or(false);
            let mut events = Vec::new();
            if let Some(ev_arr) = pv.get("events").and_then(|v| v.as_array()) {
                for ev in ev_arr {
                    let time = ev
                        .get("time")
                        .and_then(|v| v.as_f64())
                        .ok_or_else(|| "swimmer event missing `time`".to_string())?;
                    let kind_str = ev
                        .get("kind")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| "swimmer event missing `kind`".to_string())?;
                    let label = ev
                        .get("label")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(str::to_string);
                    events.push(SwimmerEvent {
                        time,
                        kind: SwimmerEventKind::from_name(kind_str),
                        label,
                    });
                }
            }
            patients.push(SwimmerPatient {
                patient_id,
                start_time,
                duration,
                cohort,
                ongoing,
                events,
            });
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = SwimmerConfig::default();
        if let Some(b) = root.get("sort_by_duration").and_then(|v| v.as_bool()) {
            cfg.sort_by_duration = b;
        }
        if let Some(h) = root.get("bar_height").and_then(|v| v.as_f64())
            && h > 0.0
        {
            cfg.bar_height = h;
        }
        if let Some(b) = root.get("show_patient_labels").and_then(|v| v.as_bool()) {
            cfg.show_patient_labels = b;
        }
        if let Some(b) = root.get("show_legend").and_then(|v| v.as_bool()) {
            cfg.show_legend = b;
        }
        if let Some(u) = root.get("time_unit").and_then(|v| v.as_str())
            && !u.is_empty()
        {
            cfg.time_unit = u.to_string();
        }
        apply_swimmer(ax, &patients, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot a genomic OncoPrint alteration matrix from a JSON specification on `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_oncoprint(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    spec_json: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let raw = unsafe { cstr_nonempty(spec_json, "spec_json") }?
            .ok_or_else(|| "spec_json must be non-null and non-empty".to_string())?;
        let root = mini_json::parse(&raw)?;

        let g_arr = root
            .get("gene_names")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "oncoprint JSON missing `gene_names`".to_string())?;
        let mut gene_names = Vec::with_capacity(g_arr.len());
        for v in g_arr {
            gene_names.push(
                v.as_str()
                    .ok_or_else(|| "oncoprint gene_name must be a string".to_string())?
                    .to_string(),
            );
        }

        let s_arr = root
            .get("sample_names")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "oncoprint JSON missing `sample_names`".to_string())?;
        let mut sample_names = Vec::with_capacity(s_arr.len());
        for v in s_arr {
            sample_names.push(
                v.as_str()
                    .ok_or_else(|| "oncoprint sample_name must be a string".to_string())?
                    .to_string(),
            );
        }

        let alt_rows = root
            .get("alterations")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "oncoprint JSON missing `alterations`".to_string())?;
        let mut alterations = Vec::with_capacity(alt_rows.len());
        for row_v in alt_rows {
            let row_arr = row_v
                .as_array()
                .ok_or_else(|| "oncoprint alterations row must be an array".to_string())?;
            let mut row = Vec::with_capacity(row_arr.len());
            for cell_v in row_arr {
                let mut cell = Vec::new();
                if let Some(arr) = cell_v.as_array() {
                    for kv in arr {
                        let s = kv.as_str().ok_or_else(|| {
                            "oncoprint alteration kind must be a string".to_string()
                        })?;
                        if !s.trim().is_empty() {
                            cell.push(AlterationKind::from_name(s).map_err(|e| e.to_string())?);
                        }
                    }
                } else if let Some(s) = cell_v.as_str()
                    && !s.trim().is_empty()
                {
                    cell.push(AlterationKind::from_name(s).map_err(|e| e.to_string())?);
                }
                row.push(cell);
            }
            alterations.push(row);
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = OncoPrintConfig::default();
        if let Some(b) = root.get("sort_genes_by_freq").and_then(|v| v.as_bool()) {
            cfg.sort_genes_by_freq = b;
        }
        if let Some(b) = root.get("sort_samples_memo").and_then(|v| v.as_bool()) {
            cfg.sort_samples_memo = b;
        }
        if let Some(b) = root.get("show_frequency_labels").and_then(|v| v.as_bool()) {
            cfg.show_frequency_labels = b;
        }
        if let Some(b) = root.get("show_sample_labels").and_then(|v| v.as_bool()) {
            cfg.show_sample_labels = b;
        }
        if let Some(b) = root.get("show_legend").and_then(|v| v.as_bool()) {
            cfg.show_legend = b;
        }
        let g_refs: Vec<&str> = gene_names.iter().map(String::as_str).collect();
        let s_refs: Vec<&str> = sample_names.iter().map(String::as_str).collect();
        apply_oncoprint(ax, &g_refs, &s_refs, &alterations, &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot a protein backbone Ramachandran `(phi, psi)` torsion-angle diagram on `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_ramachandran(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    phi: *const f64,
    psi: *const f64,
    labels: *const *const c_char,
    n: usize,
    show_crosshairs: i32,
    show_region_labels: i32,
    label_outliers: i32,
    show_legend: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let vphi = unsafe { copy_f64_slice(phi, n, "phi") }?;
        let vpsi = unsafe { copy_f64_slice(psi, n, "psi") }?;
        let lbls = if labels.is_null() {
            vec![String::new(); n]
        } else {
            unsafe { copy_cstr_array(labels, n, "labels") }?
        };
        let residues: Vec<RamachandranResidue> = (0..n)
            .map(|i| RamachandranResidue {
                phi: vphi[i],
                psi: vpsi[i],
                label: (!lbls[i].is_empty()).then(|| lbls[i].clone()),
            })
            .collect();

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cfg = RamachandranConfig {
            show_crosshairs: show_crosshairs != 0,
            show_region_labels: show_region_labels != 0,
            label_outliers: label_outliers != 0,
            show_legend: show_legend != 0,
            ..RamachandranConfig::default()
        };
        apply_ramachandran(ax, &residues, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot a circular Circos chromosome ideogram with tracks and synteny ribbons
/// from a JSON specification on `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_circos_ideogram(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    spec_json: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let raw = unsafe { cstr_nonempty(spec_json, "spec_json") }?
            .ok_or_else(|| "spec_json must be non-null and non-empty".to_string())?;
        let root = mini_json::parse(&raw)?;
        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;

        let c_arr = root
            .get("chromosomes")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "circos JSON missing `chromosomes` array".to_string())?;
        let mut chromosomes = Vec::with_capacity(c_arr.len());
        for cv in c_arr {
            let name = cv
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "circos chromosome missing `name`".to_string())?
                .to_string();
            let length = cv
                .get("length")
                .and_then(|v| v.as_f64())
                .ok_or_else(|| "circos chromosome missing numeric `length`".to_string())?;
            let color = json_opt_color(cv.get("color"), ax, &theme)?;
            let mut bands = Vec::new();
            if let Some(b_arr) = cv.get("bands").and_then(|v| v.as_array()) {
                for bv in b_arr {
                    let start = bv
                        .get("start")
                        .and_then(|v| v.as_f64())
                        .ok_or_else(|| "circos cytoband missing `start`".to_string())?;
                    let end = bv
                        .get("end")
                        .and_then(|v| v.as_f64())
                        .ok_or_else(|| "circos cytoband missing `end`".to_string())?;
                    let bname = bv
                        .get("name")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(str::to_string);
                    let bcol = json_opt_color(bv.get("color"), ax, &theme)?;
                    bands.push(Cytoband {
                        start,
                        end,
                        name: bname,
                        color: bcol,
                    });
                }
            }
            chromosomes.push(ChromosomeSpec {
                name,
                length,
                color,
                bands,
            });
        }

        let resolve_chrom = |v: Option<&mini_json::Value>, field: &str| -> Result<usize, String> {
            let val = v.ok_or_else(|| format!("circos missing `{field}`"))?;
            if let Some(idx) = val.as_usize() {
                Ok(idx)
            } else if let Some(name) = val.as_str() {
                chromosomes
                    .iter()
                    .position(|c| c.name == name)
                    .ok_or_else(|| format!("circos unknown chromosome `{name}` in `{field}`"))
            } else {
                Err(format!(
                    "circos `{field}` must be an integer index or chromosome name"
                ))
            }
        };

        let mut tracks = Vec::new();
        if let Some(t_arr) = root.get("tracks").and_then(|v| v.as_array()) {
            for tv in t_arr {
                let kind_str = tv.get("kind").and_then(|v| v.as_str()).unwrap_or("scatter");
                let kind = match kind_str.trim().to_ascii_lowercase().as_str() {
                    "scatter" | "points" => CircosTrackKind::Scatter,
                    "bar" | "bars" | "hist" | "histogram" => CircosTrackKind::Bar,
                    "line" | "polyline" => CircosTrackKind::Line,
                    other => {
                        return Err(format!(
                            "unknown circos track kind {other:?}; expected 'scatter', 'bar', or 'line'"
                        ));
                    }
                };
                let r_inner = tv
                    .get("r_inner")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| "circos track missing `r_inner`".to_string())?;
                let r_outer = tv
                    .get("r_outer")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| "circos track missing `r_outer`".to_string())?;
                let mut points = Vec::new();
                if let Some(p_arr) = tv.get("points").and_then(|v| v.as_array()) {
                    for pv in p_arr {
                        let chrom_idx = resolve_chrom(
                            pv.get("chrom_idx").or_else(|| pv.get("chrom")),
                            "chrom_idx",
                        )?;
                        let pos = pv
                            .get("pos")
                            .and_then(|v| v.as_f64())
                            .ok_or_else(|| "circos track point missing `pos`".to_string())?;
                        let value = pv
                            .get("value")
                            .and_then(|v| v.as_f64())
                            .ok_or_else(|| "circos track point missing `value`".to_string())?;
                        let color = json_opt_color(pv.get("color"), ax, &theme)?;
                        points.push(CircosTrackPoint {
                            chrom_idx,
                            pos,
                            value,
                            color,
                        });
                    }
                }
                tracks.push(CircosTrackSpec {
                    kind,
                    points,
                    r_inner,
                    r_outer,
                    vmin: tv.get("vmin").and_then(|v| v.as_f64()),
                    vmax: tv.get("vmax").and_then(|v| v.as_f64()),
                    baseline: tv.get("baseline").and_then(|v| v.as_f64()),
                    color: json_opt_color(tv.get("color"), ax, &theme)?,
                    marker_size: tv
                        .get("marker_size")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(14.0),
                    bar_width_frac: tv
                        .get("bar_width_frac")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.72),
                    alpha: tv
                        .get("alpha")
                        .and_then(|v| v.as_f64())
                        .map(|a| (a as f32).clamp(0.0, 1.0))
                        .unwrap_or(0.85),
                    show_ring_guides: tv
                        .get("show_ring_guides")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true),
                    label: tv
                        .get("label")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(str::to_string),
                });
            }
        }

        let mut ribbons = Vec::new();
        if let Some(r_arr) = root.get("ribbons").and_then(|v| v.as_array()) {
            for rv in r_arr {
                let src_chrom = resolve_chrom(rv.get("src_chrom"), "src_chrom")?;
                let src_start = rv
                    .get("src_start")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| "circos ribbon missing `src_start`".to_string())?;
                let src_end = rv
                    .get("src_end")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| "circos ribbon missing `src_end`".to_string())?;
                let dst_chrom = resolve_chrom(rv.get("dst_chrom"), "dst_chrom")?;
                let dst_start = rv
                    .get("dst_start")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| "circos ribbon missing `dst_start`".to_string())?;
                let dst_end = rv
                    .get("dst_end")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| "circos ribbon missing `dst_end`".to_string())?;
                let color = json_opt_color(rv.get("color"), ax, &theme)?;
                let alpha = rv
                    .get("alpha")
                    .and_then(|v| v.as_f64())
                    .map(|a| (a as f32).clamp(0.0, 1.0));
                let inverted = rv
                    .get("inverted")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                ribbons.push(SyntenyRibbon {
                    src_chrom,
                    src_start,
                    src_end,
                    dst_chrom,
                    dst_start,
                    dst_end,
                    color,
                    alpha,
                    inverted,
                });
            }
        }

        let mut cfg = CircosConfig::default();
        if let Some(g) = root.get("gap_deg").and_then(|v| v.as_f64()) {
            cfg.gap_deg = g;
        }
        if let Some(a) = root.get("start_angle_deg").and_then(|v| v.as_f64()) {
            cfg.start_angle_deg = a;
        }
        if let Some(a) = root.get("ribbon_alpha").and_then(|v| v.as_f64()) {
            cfg.ribbon_alpha = (a as f32).clamp(0.0, 1.0);
        }
        if let Some(b) = root.get("show_ticks").and_then(|v| v.as_bool()) {
            cfg.show_ticks = b;
        }
        if let Some(b) = root.get("show_labels").and_then(|v| v.as_bool()) {
            cfg.show_labels = b;
        }

        apply_circos_ideogram(ax, &chromosomes, &tracks, &ribbons, &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot flow cytometry events `(x, y)` with a polygon gate `(gate_x, gate_y)` on `ax_idx`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn plotato_add_cytometry_gate(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    n: usize,
    gate_x: *const f64,
    gate_y: *const f64,
    n_gate: usize,
    gate_name: *const c_char,
    plot_mode: *const c_char,
    x_logicle: i32,
    y_logicle: i32,
    transform_gate_vertices: i32,
    show_counts: i32,
    show_legend: i32,
    gate_color: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let vx = unsafe { copy_f64_slice(x, n, "x") }?;
        let vy = unsafe { copy_f64_slice(y, n, "y") }?;
        let gx = unsafe { copy_f64_slice(gate_x, n_gate, "gate_x") }?;
        let gy = unsafe { copy_f64_slice(gate_y, n_gate, "gate_y") }?;
        let poly: Vec<[f64; 2]> = gx.into_iter().zip(gy).map(|(a, b)| [a, b]).collect();
        let name = unsafe { cstr_nonempty(gate_name, "gate_name") }?;
        let mode_str = unsafe { cstr_nonempty(plot_mode, "plot_mode") }?
            .unwrap_or_else(|| "scatter".to_string());
        let mode = match mode_str.trim().to_ascii_lowercase().as_str() {
            "scatter" | "points" => CytometryPlotMode::Scatter,
            "hexbin" | "hex" | "density" => CytometryPlotMode::HexBin,
            "overlay" | "overlay_only" | "gate_only" => CytometryPlotMode::OverlayOnly,
            other => {
                return Err(format!(
                    "unknown cytometry plot_mode {other:?}; expected 'scatter', 'hexbin', or 'overlay_only'"
                ));
            }
        };
        let col_str = unsafe { cstr_nonempty(gate_color, "gate_color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let cfg = CytometryGateConfig {
            gate_name: name,
            plot_mode: mode,
            x_logicle: (x_logicle != 0).then(LogicleParams::default),
            y_logicle: (y_logicle != 0).then(LogicleParams::default),
            transform_gate_vertices: transform_gate_vertices != 0,
            gate_edgecolor: parsed_color,
            show_counts: show_counts != 0,
            show_legend: show_legend != 0,
            ..CytometryGateConfig::default()
        };
        apply_cytometry_gate(ax, &vx, &vy, &poly, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}
