use super::super::*;
use super::parsers::*;

str_enum_parser!(
    parse_cytometry_plot_mode -> CytometryPlotMode,
    "unknown cytometry plot_mode: {} (expected 'scatter', 'hexbin', or 'overlay_only')",
    {
        "scatter" | "points" | "dot" => CytometryPlotMode::Scatter,
        "hexbin" | "hex" | "density" => CytometryPlotMode::HexBin,
        "overlay" | "overlay_only" | "overlay-only" | "gate_only" | "none" => {
            CytometryPlotMode::OverlayOnly
        }
    }
);

impl FigureHandle {
    sci_cfg_fn! {
        fn sci_add_seqlogo(&mut self, axes_id: usize, pwm: &Bound<'_, PyAny>) -> ();
        pre {
            let alpha_enum = parse_seq_alphabet(alphabet)?;
            let k = alpha_enum.len();
            let (flat, n_positions) = if let Ok((data, nrows, ncols)) = extract_2d_f64(pwm) {
                if ncols != k {
                    return Err(val_err(format!("PWM has {ncols} columns but alphabet has {k} symbols")));
                }
                (data, nrows)
            } else {
                let data = extract_1d_f64(pwm)?;
                if k == 0 || !data.len().is_multiple_of(k) {
                    return Err(val_err(format!(
                        "1D PWM length ({}) is not a multiple of alphabet size ({k})", data.len()
                    )));
                }
                let npos = data.len() / k;
                (data, npos)
            };
        }
        cfg SeqLogoConfig(cycle) [
            alphabet: Option<&Bound<'_, PyAny>> => alpha_enum,
            column_width: f64, start_position: i64, position_labels: Option<Vec<String>>,
            sample_size: Option<usize>, min_letter_height: f64,
            custom_colors: Option<HashMap<String, String>> => custom_colors
                .map(|map| {
                    map.into_iter()
                        .map(|(sym, col_str)| {
                            Ok((
                                parse_single_char(&sym, "custom_colors key")?,
                                parse_color_spec(&col_str, Some(&cycle))?,
                            ))
                        })
                        .collect::<PyResult<HashMap<_, _>>>()
                })
                .transpose()?,
            alpha: f32, show_grid: bool,
        ]
        |ax, cfg, theme| { apply_seqlogo(ax, &flat, n_positions, &cfg, &theme).map_err(core_err) }
    }

    sci_cfg_fn! {
        fn sci_add_phylo_tree(
            &mut self, axes_id: usize, newick: &str,
        ) -> Vec<(String, f64, f64)>;
        pre { let tree = parse_newick(newick).map_err(core_err)?; }
        cfg PhyloConfig(cycle) [
            @enum(PhyloLayoutKind) layout, (ladderize, use_branch_lengths): bool,
            @color branch_color, branch_width: f64, show_tip_labels: bool, tip_fontsize: f64,
            @color tip_color, show_support: bool, (min_support, support_fontsize): f64,
            @color support_color,
            clade_highlights: Option<&Bound<'_, PyAny>> => parse_clade_highlights(clade_highlights, &cycle)?,
            highlight_alpha: f32, (align_tip_labels, show_scale_bar): bool,
            (circular_start_deg, circular_span_deg, circular_inner_radius): f64, zorder: i32,
        ]
        |ax, cfg, theme| { apply_phylo_tree(ax, &tree, &cfg, &theme).map_err(core_err) }
    }

    sci_cfg_fn! {
        fn sci_add_waterfall(
            &mut self, py: Python<'_>, axes_id: usize,
            patient_ids: Vec<String>, change_pct: &Bound<'_, PyAny>,
            responses: Option<Vec<Option<String>>>,
        ) -> Py<PyAny>;
        pre {
            let pcts = extract_1d_f64(change_pct)?;
            check_same_len(patient_ids.len(), pcts.len(), "patient_ids", "change_pct")?;
            if let Some(ref resps) = responses {
                check_same_len(resps.len(), pcts.len(), "responses", "change_pct")?;
            }
            let entries: Vec<WaterfallEntry> = (0..pcts.len())
                .map(|i| {
                    let response = responses
                        .as_ref()
                        .and_then(|r| r[i].as_deref())
                        .map(|s| RecistResponse::from_name(s).map_err(core_err))
                        .transpose()?;
                    Ok(WaterfallEntry { patient_id: patient_ids[i].clone(), change_pct: pcts[i], response })
                })
                .collect::<PyResult<_>>()?;
        }
        cfg WaterfallConfig(cycle) [
            sort_descending: bool, bar_width: f64, alpha: f32, @color edgecolor,
            (edgewidth, pd_threshold, pr_threshold): f64,
            (show_thresholds, show_zero_line, show_threshold_labels): bool,
            show_patient_labels: Option<bool>, show_legend: bool, clamp_pct: Option<(f64, f64)>,
            @color(cr_color, pr_color, sd_color, pd_color), zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let l = apply_waterfall(ax, &entries, &cfg, &theme).map_err(core_err)?;
            py_dict_obj!(py, {
                "sorted_indices" => l.sorted_indices, "cr_count" => l.cr_count,
                "pr_count" => l.pr_count, "sd_count" => l.sd_count, "pd_count" => l.pd_count,
                "orr_pct" => l.orr_pct, "dcr_pct" => l.dcr_pct,
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_swimmer(
            &mut self, py: Python<'_>, axes_id: usize, patients: &Bound<'_, PyAny>,
        ) -> Py<PyAny>;
        pre { let parsed_patients = parse_swimmer_patients(patients)?; }
        cfg SwimmerConfig(cycle) [
            sort_by_duration: bool, bar_height: f64, alpha: f32,
            (edgewidth, marker_size, arrow_length_frac, arrow_head_length, arrow_head_width): f64,
            @colors cohort_colors, (show_patient_labels, show_legend): bool,
            @str time_unit, zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let l = apply_swimmer(ax, &parsed_patients, &cfg, &theme).map_err(core_err)?;
            py_dict_obj!(py, {
                "sorted_indices" => l.sorted_indices, "cohorts" => l.cohorts,
                "ongoing_count" => l.ongoing_count, "max_end_time" => l.max_end_time,
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_oncoprint(
            &mut self, py: Python<'_>, axes_id: usize,
            gene_names: Vec<String>, sample_names: Vec<String>, alterations: &Bound<'_, PyAny>,
        ) -> Py<PyAny>;
        pre { let parsed_alts = parse_oncoprint_alterations(alterations)?; }
        cfg OncoPrintConfig(cycle) [
            (sort_genes_by_freq, sort_samples_memo): bool,
            (col_gap, row_gap, mutation_height_frac): f64,
            @color background_color, show_frequency_labels: bool, frequency_fontsize: f64,
            (show_sample_labels, show_legend): bool,
            custom_colors: Option<HashMap<String, String>> => {
                let mut custom_map = BTreeMap::new();
                if let Some(map) = custom_colors {
                    for (k, v) in map {
                        custom_map.insert(
                            AlterationKind::from_name(&k).map_err(core_err)?,
                            parse_color_spec(&v, Some(&cycle))?,
                        );
                    }
                }
                custom_map
            },
        ]
        |ax, cfg, theme| {
            let (g_refs, s_refs) = (str_refs(&gene_names), str_refs(&sample_names));
            let l = apply_oncoprint(ax, &g_refs, &s_refs, &parsed_alts, &cfg, &theme).map_err(core_err)?;
            py_dict_obj!(py, {
                "gene_order" => l.gene_order, "sample_order" => l.sample_order,
                "gene_frequencies" => l.gene_frequencies,
                "altered_sample_fraction" => l.altered_sample_fraction,
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_ramachandran(
            &mut self, py: Python<'_>, axes_id: usize,
            phi: &Bound<'_, PyAny>, psi: &Bound<'_, PyAny>, labels: Option<Vec<Option<String>>>,
        ) -> Py<PyAny>;
        pre {
            let (phis, psis) = (extract_1d_f64(phi)?, extract_1d_f64(psi)?);
            check_same_len(phis.len(), psis.len(), "phi", "psi")?;
            if let Some(ref lbls) = labels { check_same_len(lbls.len(), phis.len(), "labels", "phi")?; }
            let residues: Vec<RamachandranResidue> = (0..phis.len())
                .map(|i| RamachandranResidue {
                    phi: phis[i], psi: psis[i], label: labels.as_ref().and_then(|l| l[i].clone()),
                })
                .collect();
        }
        cfg RamachandranConfig(cycle) [
            @color favored_region_color, favored_region_alpha: f32,
            @color allowed_region_color, allowed_region_alpha: f32,
            @color(favored_point_color, allowed_point_color, outlier_point_color),
            (marker_size, outlier_marker_size): f64, point_alpha: f32,
            (show_crosshairs, show_region_labels, label_outliers, show_legend): bool,
            zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let l = apply_ramachandran(ax, &residues, &cfg, &theme).map_err(core_err)?;
            let classes: Vec<Option<&'static str>> = l
                .classifications
                .iter()
                .map(|c| {
                    c.map(|k| match k {
                        RamachandranClass::Favored => "favored",
                        RamachandranClass::Allowed => "allowed",
                        RamachandranClass::Outlier => "outlier",
                    })
                })
                .collect();
            py_dict_obj!(py, {
                "favored_count" => l.favored_count, "allowed_count" => l.allowed_count,
                "outlier_count" => l.outlier_count, "total_valid" => l.total_valid,
                "favored_pct" => l.favored_pct, "allowed_pct" => l.allowed_pct,
                "outlier_pct" => l.outlier_pct, "classifications" => classes,
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_circos_ideogram(
            &mut self, py: Python<'_>, axes_id: usize,
            chromosomes: &Bound<'_, PyAny>, tracks: Option<&Bound<'_, PyAny>>,
            ribbons: Option<&Bound<'_, PyAny>>,
        ) -> Py<PyAny>;
        pre {
            let parsed_chroms = parse_circos_chroms(chromosomes, &cycle)?;
            let parsed_tracks = parse_circos_tracks(tracks, &cycle)?;
            let parsed_ribbons = parse_circos_ribbons(ribbons, &cycle)?;
        }
        cfg CircosConfig(cycle) [
            (ideogram_r_inner, ideogram_r_outer, gap_deg, start_angle_deg): f64,
            ribbon_radius: Option<f64>, bezier_tension: f64, ribbon_alpha: f32,
            bezier_steps: usize, tick_step: Option<f64>,
            (show_ticks, show_labels): bool, (label_fontsize, tick_fontsize): f64,
        ]
        |ax, cfg, theme| {
            let l = apply_circos_ideogram(ax, &parsed_chroms, &parsed_tracks, &parsed_ribbons, &cfg, &theme)
                .map_err(core_err)?;
            py_dict_obj!(py, {
                "arcs" => py_dict_list!(py, l.arcs, |arc| {
                    "chrom_idx" => arc.chrom_idx, "name" => arc.name, "length" => arc.length,
                    "theta_start" => arc.theta_start, "theta_end" => arc.theta_end,
                }),
                "ribbon_count" => l.ribbon_count,
                "track_point_count" => l.track_point_count,
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_cytometry_gate(
            &mut self, py: Python<'_>, axes_id: usize,
            x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>, gate_polygon: &Bound<'_, PyAny>,
        ) -> Py<PyAny>;
        pre {
            let (xs, ys, poly) = (extract_1d_f64(x)?, extract_1d_f64(y)?, extract_points_2d(gate_polygon)?);
            let mode = parse_cytometry_plot_mode(plot_mode)?;
            if matches!(mode, CytometryPlotMode::HexBin) { self.sci_validate_colormap(hexbin_colormap)?; }
        }
        cfg CytometryGateConfig(cycle) [
            gate_name: Option<String>,
            plot_mode: &str => mode,
            x_logicle: Option<&Bound<'_, PyAny>> => parse_logicle_params_obj(x_logicle)?,
            y_logicle: Option<&Bound<'_, PyAny>> => parse_logicle_params_obj(y_logicle)?,
            transform_gate_vertices: bool, @color(gate_edgecolor, gate_facecolor),
            gate_fill_alpha: f32, gate_linewidth: f64, @line gate_linestyle,
            @color(gated_color, ungated_color), marker_size: f64, point_alpha: f32,
            hexbin_gridsize: usize, @str hexbin_colormap, show_counts: bool,
            label_fontsize: f64, show_legend: bool, zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let res = apply_cytometry_gate(ax, &xs, &ys, &poly, &cfg, &theme).map_err(core_err)?;
            py_dict_obj!(py, {
                "total_events" => res.total_events, "gated_events" => res.gated_events,
                "gated_pct" => res.gated_pct, "centroid" => (res.centroid[0], res.centroid[1]),
                "inside_mask" => res.inside_mask,
            })
        }
    }
}
