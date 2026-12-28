use super::super::*;
use super::parsers::*;

impl FigureHandle {
    // ------------------------------------------------------------------------
    // Biosciences, Genomics, Phylogeny, Survival, Clinical & Structural Biology
    // ------------------------------------------------------------------------

    sci_cfg_fn! {
        fn sci_add_stat_brackets(
            &mut self, axes_id: usize, brackets: &Bound<'_, PyAny>,
        ) -> ();
        pre { let parsed = parse_stat_brackets(brackets)?; }
        cfg StatBracketConfig(cycle) [
            @color(color, text_color), linewidth: f64, @line linestyle, fontsize: f64,
            font_weight: &str => parse_font_weight(font_weight)?,
            pvalue_format: &str => PValueFormat::from_name(pvalue_format).ok_or_else(|| {
                val_err(format!("unknown pvalue_format: {pvalue_format} (expected 'stars', 'scientific', or 'both')"))
            })?,
            (tip_height_frac, tier_step_frac, base_offset_frac, text_offset_frac, top_headroom_frac): f64,
            hide_ns: bool, alpha: f64, auto_expand_ylim: bool, y_base: Option<f64>, zorder: i32,
        ]
        |ax, cfg, theme| { apply_stat_brackets(ax, &parsed, &cfg, &theme); Ok(()) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sci_add_dendrogram(
        &mut self,
        axes_id: usize,
        layout_or_data: &Bound<'_, PyAny>,
        orientation: &str,
        color: Option<&str>,
        linewidth: f64,
        metric: &str,
        method: &str,
    ) -> PyResult<Vec<usize>> {
        let layout = if let Ok(dict) = layout_or_data.cast::<PyDict>() {
            DendrogramLayout {
                leaf_order: dict_req!(
                    dict,
                    "leaf_order",
                    "dendrogram layout dict needs 'leaf_order'"
                ),
                segments: dict_req!(dict, "segments", "dendrogram layout dict needs 'segments'"),
                max_height: dict_req!(
                    dict,
                    "max_height",
                    "dendrogram layout dict needs 'max_height'"
                ),
            }
        } else {
            let (flat, n_rows, n_cols) = extract_2d_f64(layout_or_data)?;
            hierarchical_cluster(
                &flat,
                n_rows,
                n_cols,
                DistanceMetric::from_name(metric).map_err(core_err)?,
                LinkageMethod::from_name(method).map_err(core_err)?,
            )
            .map_err(core_err)?
        };
        let orient = DendrogramOrientation::from_name(orientation).map_err(core_err)?;
        let (theme, cycle) = self.sci_theme_and_cycle(axes_id)?;
        let col = opt_color(color, &cycle)?;
        let order = layout.leaf_order.clone();
        apply_dendrogram(
            self.axes_mut(axes_id)?,
            &layout,
            orient,
            col,
            linewidth,
            &theme,
        );
        Ok(order)
    }

    sci_cfg_fn! {
        fn sci_add_kaplan_meier(
            &mut self, py: Python<'_>, axes_id: usize, groups: &Bound<'_, PyAny>,
        ) -> Py<PyAny>;
        pre { let parsed_groups = parse_km_groups(groups, &cycle)?; }
        cfg KmConfig(cycle) [
            alpha_ci: f64, show_ci: bool, ci_alpha: f32, show_censors: bool, censor_size: f64,
            (show_median, show_pvalue): bool, (linewidth, fontsize): f64, zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let summary = apply_kaplan_meier(ax, &parsed_groups, &cfg, &theme).map_err(core_err)?;
            let py_curves = PyList::empty(py);
            for c in &summary.curves {
                py_curves.append(km_curve_to_pydict(py, c)?)?;
            }
            let group_colors: Vec<String> = summary.group_colors.iter().map(|c| c.to_hex()).collect();
            py_dict_obj!(py, {
                "curves" => py_curves,
                "log_rank_chi2" => summary.log_rank_chi2,
                "log_rank_pvalue" => summary.log_rank_pvalue,
                "group_colors" => group_colors,
            })
        }
    }

    pub(crate) fn sci_add_risk_table(
        &mut self,
        axes_id: usize,
        group_names: Vec<String>,
        eval_times: &Bound<'_, PyAny>,
        counts: Vec<Vec<usize>>,
        colors: Option<Vec<String>>,
    ) -> PyResult<()> {
        let et = extract_1d_f64(eval_times)?;
        let (theme, cycle) = self.sci_theme_and_cycle(axes_id)?;
        let cols = opt_color_vec(colors, &cycle)?.unwrap_or_default();
        apply_risk_table(
            self.axes_mut(axes_id)?,
            &group_names,
            &et,
            &counts,
            &cols,
            &theme,
        );
        Ok(())
    }

    sci_cfg_fn! {
        fn sci_add_dose_response(
            &mut self, py: Python<'_>, axes_id: usize, curves: &Bound<'_, PyAny>,
        ) -> Vec<Py<PyAny>>;
        pre { let parsed = parse_dose_curves(curves, &cycle)?; }
        cfg DoseResponseConfig(cycle) [
            curve_points: usize,
            (show_replicates, show_errorbars, use_sem, show_ic50_lines, show_ic50_badge): bool,
            dose_unit: Option<String>,
            (linewidth, replicate_size, mean_marker_size, capsize, fontsize): f64,
            zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let fits = apply_dose_response(ax, &parsed, &cfg, &theme).map_err(core_err)?;
            fits.iter().map(|fit| hill_fit_to_pydict(py, fit)).collect()
        }
    }

    sci_cfg_fn! {
        fn sci_add_manhattan(
            &mut self, axes_id: usize, chroms: Vec<String>,
            positions: &Bound<'_, PyAny>, pvalues: &Bound<'_, PyAny>, labels: Option<Vec<String>>,
        ) -> ();
        pre { let (pos, pvals) = (extract_1d_f64(positions)?, extract_1d_f64(pvalues)?); }
        cfg ManhattanConfig(cycle) [
            chrom_order: Option<Vec<String>>, chrom_gap: Option<f64>,
            (chrom_gap_frac, min_p_clamp): f64, max_neg_log10_p: Option<f64>,
            genome_wide_p: f64, suggestive_p: Option<f64>, show_thresholds: bool,
            @colors_empty colors, highlight_significant: bool, @color highlight_color,
            (marker_size, sig_marker_size): f64, alpha: f32, top_n_labels: usize,
            label_p_thresh: Option<f64>, (clump_window_frac, label_fontsize, tick_rotation_x): f64,
        ]
        |ax, cfg, theme| {
            let (chrom_refs, lbl_refs) = (str_refs(&chroms), opt_str_refs(&labels));
            apply_manhattan(ax, &chrom_refs, &pos, &pvals, lbl_refs.as_deref(), &cfg, &theme)
                .map_err(core_err)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sci_add_miami(
        &mut self,
        axes_id: usize,
        chroms_top: Vec<String>,
        pos_top: &Bound<'_, PyAny>,
        p_top: &Bound<'_, PyAny>,
        chroms_bottom: Vec<String>,
        pos_bottom: &Bound<'_, PyAny>,
        p_bottom: &Bound<'_, PyAny>,
        labels_top: Option<Vec<String>>,
        labels_bottom: Option<Vec<String>>,
        chrom_order: Option<Vec<String>>,
        chrom_gap: Option<f64>,
        chrom_gap_frac: f64,
        min_p_clamp: f64,
        max_neg_log10_p: Option<f64>,
        genome_wide_p: f64,
        suggestive_p: Option<f64>,
        show_thresholds: bool,
        top_colors: Option<Vec<String>>,
        bottom_colors: Option<Vec<String>>,
        highlight_significant: bool,
        top_highlight_color: Option<&str>,
        bottom_highlight_color: Option<&str>,
        top_label: Option<String>,
        bottom_label: Option<String>,
        marker_size: f64,
        sig_marker_size: f64,
        alpha: f32,
        top_n_labels: usize,
        label_p_thresh: Option<f64>,
        clump_window_frac: f64,
        label_fontsize: f64,
        tick_rotation_x: f64,
    ) -> PyResult<()> {
        let (pt, pvt, pb, pvb) = (
            extract_1d_f64(pos_top)?,
            extract_1d_f64(p_top)?,
            extract_1d_f64(pos_bottom)?,
            extract_1d_f64(p_bottom)?,
        );
        let (theme, cycle) = self.sci_theme_and_cycle(axes_id)?;
        let cfg = MiamiConfig {
            base: ManhattanConfig {
                chrom_order,
                chrom_gap,
                chrom_gap_frac,
                min_p_clamp,
                max_neg_log10_p,
                genome_wide_p,
                suggestive_p,
                show_thresholds,
                colors: Vec::new(),
                highlight_significant,
                highlight_color: None,
                marker_size,
                sig_marker_size,
                alpha,
                top_n_labels,
                label_p_thresh,
                clump_window_frac,
                label_fontsize,
                tick_rotation_x,
            },
            top_colors: opt_color_vec(top_colors, &cycle)?.unwrap_or_default(),
            bottom_colors: opt_color_vec(bottom_colors, &cycle)?.unwrap_or_default(),
            top_highlight_color: opt_color(top_highlight_color, &cycle)?,
            bottom_highlight_color: opt_color(bottom_highlight_color, &cycle)?,
            top_label,
            bottom_label,
        };
        let (ct_refs, cb_refs) = (str_refs(&chroms_top), str_refs(&chroms_bottom));
        let (lt_refs, lb_refs) = (opt_str_refs(&labels_top), opt_str_refs(&labels_bottom));
        apply_miami(
            self.axes_mut(axes_id)?,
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
        .map_err(core_err)
    }

    sci_cfg_fn! {
        fn sci_add_scrna_dotplot(
            &mut self, axes_id: usize, groups: Vec<String>, genes: Vec<String>,
            pct_expressed: &Bound<'_, PyAny>, mean_expr: &Bound<'_, PyAny>,
        ) -> ();
        pre {
            let (pct, mean) = (extract_1d_or_2d_flat_f64(pct_expressed)?, extract_1d_or_2d_flat_f64(mean_expr)?);
            self.sci_validate_colormap(colormap)?;
        }
        cfg ScRnaDotPlotConfig(cycle) [
            @str colormap,
            color_norm: Option<&Bound<'_, PyAny>> => color_norm
                .filter(|o| !o.is_none())
                .map(parse_color_norm)
                .transpose()?
                .unwrap_or(plotato_core::ColorNorm::Linear),
            (vmin, vmax): Option<f64>, (min_dot_size, max_dot_size, min_pct_threshold): f64,
            @color edgecolor, edgewidth: f64, alpha: f32, show_grid: bool,
            gene_label_rotation: f64, label: Option<String>,
        ]
        |ax, cfg, theme| {
            let (g_refs, gene_refs) = (str_refs(&groups), str_refs(&genes));
            apply_scrna_dotplot(ax, &g_refs, &gene_refs, &pct, &mean, &cfg, &theme).map_err(core_err)
        }
    }

    sci_cfg_fn! {
        fn sci_add_upset_panels(
            &mut self, py: Python<'_>, bars_axes_id: usize, matrix_axes_id: usize,
            set_names: Vec<String>, masks: Option<&Bound<'_, PyAny>>,
            sets: Option<&Bound<'_, PyAny>>, set_sizes_axes_id: Option<usize>,
        ) -> Py<PyAny>;
        pre {
            let _ = self.axes_ref(matrix_axes_id)?;
            if let Some(sid) = set_sizes_axes_id { let _ = self.axes_ref(sid)?; }
        }
        cfg UpSetConfig(cycle) [
            sort_by: &str => parse_upset_sort_by(sort_by)?,
            (min_count, min_degree): usize, max_intersections: Option<usize>,
            @color(bar_color, set_size_color, active_dot_color, inactive_dot_color, stripe_color),
            stripe_alpha: f32, (dot_size, connector_linewidth, bar_width): f64,
            show_counts: bool, count_fontsize: f64,
            (invert_set_size_x, show_set_labels_on_matrix, show_set_labels_on_bars): bool,
        ]
        |cfg, theme| {
            let data = build_upset_data(&set_names, masks, sets, &cfg)?;
            apply_upset_bars(self.axes_mut(bars_axes_id)?, &data, &cfg, &theme).map_err(core_err)?;
            apply_upset_matrix(self.axes_mut(matrix_axes_id)?, &data, &cfg, &theme).map_err(core_err)?;
            if let Some(sid) = set_sizes_axes_id {
                apply_upset_set_sizes(self.axes_mut(sid)?, &data, &cfg, &theme).map_err(core_err)?;
            }
            upset_data_to_pydict(py, &data)
        }
    }

    sci_cfg_fn! {
        fn sci_add_gene_track(
            &mut self, axes_id: usize, gene_name: &str, exons: &Bound<'_, PyAny>, strand: &str,
            coverage_positions: Option<&Bound<'_, PyAny>>,
            coverage_depth: Option<&Bound<'_, PyAny>>,
            junctions: Option<&Bound<'_, PyAny>>,
        ) -> ();
        pre {
            let gene = GeneModel {
                name: gene_name.to_string(),
                strand: Strand::from_name(strand).map_err(core_err)?,
                exons: parse_exons(exons)?,
            };
            let coverage = match (
                coverage_positions.filter(|o| !o.is_none()),
                coverage_depth.filter(|o| !o.is_none()),
            ) {
                (Some(p), Some(d)) => Some(CoverageTrack {
                    positions: extract_1d_f64(p)?,
                    depth: extract_1d_f64(d)?,
                }),
                (None, None) => None,
                _ => return Err(val_err("coverage_positions and coverage_depth must both be provided together")),
            };
            let parsed_junctions = parse_splice_junctions(junctions)?;
        }
        cfg GeneTrackConfig(cycle) [
            @color(exon_color, utr_color, intron_color, coverage_color), coverage_alpha: f32,
            @color junction_color, junction_alpha: f32, min_junction_reads: usize,
            (min_arc_linewidth, max_arc_linewidth): f64, arc_samples: usize,
            chevron_spacing_frac: f64, (show_junction_labels, show_gene_name): bool, label_fontsize: f64,
        ]
        |ax, cfg, theme| {
            apply_gene_track(ax, &gene, coverage.as_ref(), &parsed_junctions, &cfg, &theme).map_err(core_err)
        }
    }
}
