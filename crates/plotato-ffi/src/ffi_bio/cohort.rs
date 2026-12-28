use crate::json_parse::*;
use crate::prelude::*;
use crate::*;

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
