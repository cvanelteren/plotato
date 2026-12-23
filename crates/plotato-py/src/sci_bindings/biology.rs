use super::*;

str_enum_parser!(
    parse_exon_kind -> ExonKind,
    "unknown exon kind: {} (expected 'cds' or 'utr')",
    {
        "cds" | "coding" => ExonKind::Cds,
        "utr" | "noncoding" | "5utr" | "3utr" => ExonKind::Utr,
    }
);

str_enum_parser!(
    parse_circos_track_kind -> CircosTrackKind,
    "unknown circos track kind: {} (expected 'scatter', 'bar', or 'line')",
    {
        "scatter" | "points" | "dot" | "dots" => CircosTrackKind::Scatter,
        "bar" | "bars" | "hist" | "histogram" => CircosTrackKind::Bar,
        "line" | "lines" | "curve" => CircosTrackKind::Line,
    }
);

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

fn parse_seq_alphabet(obj: Option<&Bound<'_, PyAny>>) -> PyResult<SeqAlphabet> {
    let Some(obj) = obj.filter(|o| !o.is_none()) else {
        return Ok(SeqAlphabet::Dna);
    };
    if let Ok(s) = obj.extract::<String>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "dna" => Ok(SeqAlphabet::Dna),
            "rna" => Ok(SeqAlphabet::Rna),
            "protein" | "aa" | "amino" | "amino_acid" => Ok(SeqAlphabet::Protein),
            _ => {
                let chars: Vec<char> = s.chars().collect();
                if chars.is_empty() {
                    return Err(val_err("custom alphabet must not be empty"));
                }
                Ok(SeqAlphabet::Custom(chars))
            }
        };
    }
    if let Ok(syms) = obj.extract::<Vec<String>>() {
        let chars: Vec<char> = syms
            .iter()
            .map(|sym| parse_single_char(sym, "alphabet symbol"))
            .collect::<PyResult<_>>()?;
        if chars.is_empty() {
            return Err(val_err("custom alphabet must not be empty"));
        }
        return Ok(SeqAlphabet::Custom(chars));
    }
    Err(val_err(
        "alphabet must be 'dna', 'rna', 'protein', or a sequence of single-character strings",
    ))
}

fn parse_logicle_params_obj(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<LogicleParams>> {
    let Some(obj) = obj.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    if obj.is_instance_of::<PyBool>() {
        return Ok(obj.extract::<bool>()?.then(LogicleParams::default));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut p = LogicleParams::default();
        dict_assign!(dict, p, { t: ["t", "T"], m: ["m", "M"], w: ["w", "W"], a: ["a", "A"] });
        return Ok(Some(p));
    }
    if let Ok(tup) = obj.cast::<PyTuple>() {
        let mut p = LogicleParams::default();
        if tup.len() >= 1 {
            p.t = tup.get_item(0)?.extract()?;
        }
        if tup.len() >= 2 {
            p.m = tup.get_item(1)?.extract()?;
        }
        if tup.len() >= 3 {
            p.w = tup.get_item(2)?.extract()?;
        }
        if tup.len() >= 4 {
            p.a = tup.get_item(3)?.extract()?;
        }
        return Ok(Some(p));
    }
    Err(val_err(
        "logicle params must be None, bool, dict ({t, m, w, a}), or tuple (t, m, w, a)",
    ))
}

fn parse_stat_brackets(brackets: &Bound<'_, PyAny>) -> PyResult<Vec<StatBracket>> {
    parse_py_seq(brackets, "brackets must be a sequence", |i, item| {
        if let Ok(d) = item.cast::<PyDict>() {
            Ok(StatBracket {
                x1: dict_req!(d, "x1", "bracket dict requires 'x1'"),
                x2: dict_req!(d, "x2", "bracket dict requires 'x2'"),
                label: dict_opt!(d, "label"),
                pvalue: dict_opt!(d, ["pvalue", "p"]),
                y: dict_opt!(d, "y"),
            })
        } else if let Ok(tup) = item.cast::<PySequence>() {
            if !(3..=4).contains(&tup.len()?) {
                return Err(val_err(format!(
                    "bracket tuple at index {i} must have 3 or 4 items: (x1, x2, label_or_p[, y])"
                )));
            }
            let third = tup.get_item(2)?;
            let (label, pvalue) = if let Ok(s) = third.extract::<String>() {
                (Some(s), None)
            } else if let Ok(p) = third.extract::<f64>() {
                (None, Some(p))
            } else {
                return Err(val_err(format!(
                    "bracket third item at index {i} must be a label str or numeric p-value"
                )));
            };
            Ok(StatBracket {
                x1: tup.get_item(0)?.extract()?,
                x2: tup.get_item(1)?.extract()?,
                label,
                pvalue,
                y: seq_opt!(tup, 3 => f64),
            })
        } else {
            Err(val_err(format!("invalid stat bracket at index {i}")))
        }
    })
}

fn parse_km_groups(groups: &Bound<'_, PyAny>, cycle: &ColorCycle) -> PyResult<Vec<KmGroupInput>> {
    parse_py_seq(groups, "groups must be a sequence", |i, item| {
        if let Ok(d) = item.cast::<PyDict>() {
            let t_obj = d
                .get_item("times")?
                .ok_or_else(|| val_err("KM group dict requires 'times'"))?;
            let e_obj = d
                .get_item("events")?
                .ok_or_else(|| val_err("KM group dict requires 'events'"))?;
            Ok(KmGroupInput {
                label: dict_opt!(d, "label" => String)
                    .unwrap_or_else(|| format!("Group {}", i + 1)),
                times: extract_1d_f64(&t_obj)?,
                events: extract_bool_1d(&e_obj)?,
                color: dict_opt_color(d, "color", cycle)?,
            })
        } else if let Ok(tup) = item.cast::<PySequence>() {
            if !(3..=4).contains(&tup.len()?) {
                return Err(val_err(format!(
                    "KM group tuple at index {i} must be (label, times, events[, color])"
                )));
            }
            Ok(KmGroupInput {
                label: tup.get_item(0)?.extract()?,
                times: extract_1d_f64(&tup.get_item(1)?)?,
                events: extract_bool_1d(&tup.get_item(2)?)?,
                color: seq_opt_color(tup, 3, cycle)?,
            })
        } else {
            Err(val_err(format!("invalid KM group at index {i}")))
        }
    })
}

fn parse_dose_curves(
    curves: &Bound<'_, PyAny>,
    cycle: &ColorCycle,
) -> PyResult<Vec<DoseCurveInput>> {
    parse_py_seq(curves, "curves must be a sequence", |i, item| {
        if let Ok(d) = item.cast::<PyDict>() {
            let d_obj = d
                .get_item("doses")?
                .ok_or_else(|| val_err("dose curve dict requires 'doses'"))?;
            let r_obj = d
                .get_item("responses")?
                .ok_or_else(|| val_err("dose curve dict requires 'responses'"))?;
            Ok(DoseCurveInput {
                label: dict_opt!(d, "label" => String)
                    .unwrap_or_else(|| format!("Compound {}", i + 1)),
                doses: extract_1d_f64(&d_obj)?,
                responses: extract_1d_f64(&r_obj)?,
                color: dict_opt_color(d, "color", cycle)?,
                marker: dict_opt!(d, "marker" => String)
                    .map(|m| parse_marker(&m))
                    .transpose()?,
            })
        } else if let Ok(tup) = item.cast::<PySequence>() {
            if !(3..=5).contains(&tup.len()?) {
                return Err(val_err(format!(
                    "dose curve tuple at index {i} must be (label, doses, responses[, color[, marker]])"
                )));
            }
            Ok(DoseCurveInput {
                label: tup.get_item(0)?.extract()?,
                doses: extract_1d_f64(&tup.get_item(1)?)?,
                responses: extract_1d_f64(&tup.get_item(2)?)?,
                color: seq_opt_color(tup, 3, cycle)?,
                marker: seq_opt!(tup, 4 => String)
                    .map(|m| parse_marker(&m))
                    .transpose()?,
            })
        } else {
            Err(val_err(format!("invalid dose curve at index {i}")))
        }
    })
}

fn parse_exons(exons: &Bound<'_, PyAny>) -> PyResult<Vec<Exon>> {
    parse_py_seq(exons, "exons must be a sequence", |i, item| {
        parse_item_variants!(
            item,
            format!("invalid exon at index {i}: expected (start, end[, kind]) or dict"),
            dict(d) => Ok(Exon {
                start: dict_req!(d, "start", "exon dict requires 'start'"),
                end: dict_req!(d, "end", "exon dict requires 'end'"),
                kind: match dict_opt!(d, "kind" => String) {
                    Some(k) => parse_exon_kind(&k)?,
                    None => ExonKind::Cds,
                },
            }),
            ((start, end), (f64, f64)) => Ok(Exon::cds(start, end)),
            ((start, end, kind_s), (f64, f64, String)) => Ok(Exon {
                start, end, kind: parse_exon_kind(&kind_s)?,
            }),
        )
    })
}

fn parse_splice_junctions(junctions: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<SpliceJunction>> {
    parse_opt_py_seq(junctions, "junctions must be a sequence", |i, item| {
        parse_item_variants!(
            item,
            format!("invalid splice junction at index {i}"),
            dict(d) => Ok(SpliceJunction {
                start: dict_req!(d, "start", "junction dict requires 'start'"),
                end: dict_req!(d, "end", "junction dict requires 'end'"),
                count: dict_req!(d, "count", "junction dict requires 'count'"),
                label: dict_opt!(d, "label"),
            }),
            ((start, end, count), (f64, f64, usize)) => Ok(SpliceJunction::new(start, end, count)),
            ((start, end, count, label), (f64, f64, usize, Option<String>)) => {
                Ok(SpliceJunction { start, end, count, label })
            },
        )
    })
}

fn parse_clade_highlights(
    clade_highlights: Option<&Bound<'_, PyAny>>,
    cycle: &ColorCycle,
) -> PyResult<Vec<CladeHighlight>> {
    parse_opt_py_seq(
        clade_highlights,
        "clade_highlights must be a sequence",
        |i, item| {
            parse_item_variants!(
                item,
                format!("invalid clade highlight at index {i}"),
                dict(d) => {
                    let tips_obj = dict_get_any(d, &["node_name_or_tips", "tips"])?.ok_or_else(|| {
                        val_err("clade highlight dict requires 'node_name_or_tips' or 'tips'")
                    })?;
                    let tips = if let Ok(s) = tips_obj.extract::<String>() {
                        vec![s]
                    } else {
                        tips_obj.extract::<Vec<String>>()?
                    };
                    Ok(CladeHighlight {
                        node_name_or_tips: tips,
                        color: dict_opt_color(d, "color", cycle)?.unwrap_or_else(|| cycle.color_at(i)),
                        label: dict_opt!(d, "label"),
                    })
                },
                ((tips, col_s), (Vec<String>, String)) => {
                    Ok(CladeHighlight::new(tips, parse_color_spec(&col_s, Some(cycle))?))
                },
                ((tips, col_s, label), (Vec<String>, String, Option<String>)) => Ok(CladeHighlight {
                    node_name_or_tips: tips,
                    color: parse_color_spec(&col_s, Some(cycle))?,
                    label,
                }),
            )
        },
    )
}

fn parse_swimmer_patients(patients: &Bound<'_, PyAny>) -> PyResult<Vec<SwimmerPatient>> {
    parse_py_seq(
        patients,
        "patients must be a sequence of dicts",
        |i, item| {
            let dict = item
                .cast::<PyDict>()
                .map_err(|_| val_err(format!("swimmer patient at index {i} must be a dict")))?;
            let events = parse_opt_py_seq(
                dict.get_item("events")?.as_ref(),
                "patient 'events' must be a sequence",
                |j, ev_item| {
                    parse_item_variants!(
                        ev_item,
                        format!("invalid swimmer event at patient {i}, event {j}"),
                        dict(ed) => {
                            let kind_s = dict_req!(ed, "kind" => String, "swimmer event dict requires 'kind'");
                            Ok(SwimmerEvent {
                                time: dict_req!(ed, "time", "swimmer event dict requires 'time'"),
                                kind: SwimmerEventKind::from_name(&kind_s),
                                label: dict_opt!(ed, "label"),
                            })
                        },
                        ((time, kind_s), (f64, String)) => {
                            Ok(SwimmerEvent::new(time, SwimmerEventKind::from_name(&kind_s)))
                        },
                        ((time, kind_s, label), (f64, String, Option<String>)) => Ok(SwimmerEvent {
                            time, kind: SwimmerEventKind::from_name(&kind_s), label,
                        }),
                    )
                },
            )?;
            Ok(SwimmerPatient {
                patient_id: dict_opt!(dict, ["patient_id", "id"] => String)
                    .unwrap_or_else(|| format!("P{}", i + 1)),
                start_time: dict_opt!(dict, "start_time" => f64).unwrap_or(0.0),
                duration: dict_req!(dict, "duration", "swimmer patient dict requires 'duration'"),
                cohort: dict_opt!(dict, "cohort" => String).unwrap_or_else(|| "Cohort".to_string()),
                ongoing: dict_opt!(dict, "ongoing" => bool).unwrap_or(false),
                events,
            })
        },
    )
}

fn parse_oncoprint_alterations(
    alterations: &Bound<'_, PyAny>,
) -> PyResult<Vec<Vec<Vec<AlterationKind>>>> {
    let parse_tokens = |tokens: Vec<&str>| -> PyResult<Vec<AlterationKind>> {
        tokens
            .into_iter()
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(|t| AlterationKind::from_name(t).map_err(core_err))
            .collect()
    };
    parse_py_seq(
        alterations,
        "alterations must be a 2D sequence [n_genes][n_samples]",
        |g, row_item| {
            parse_py_seq(
                row_item,
                &format!("alterations row {g} must be a sequence"),
                |s, cell| {
                    if cell.is_none() {
                        Ok(Vec::new())
                    } else if let Ok(st) = cell.extract::<String>() {
                        parse_tokens(st.split([';', ',']).collect())
                    } else if let Ok(list) = cell.extract::<Vec<String>>() {
                        parse_tokens(str_refs(&list))
                    } else {
                        Err(val_err(format!(
                            "invalid oncoprint cell at gene {g}, sample {s}"
                        )))
                    }
                },
            )
        },
    )
}

fn parse_circos_chroms(
    chromosomes: &Bound<'_, PyAny>,
    cycle: &ColorCycle,
) -> PyResult<Vec<ChromosomeSpec>> {
    parse_py_seq(chromosomes, "chromosomes must be a sequence", |i, item| {
        parse_item_variants!(
            item,
            format!("invalid chromosome at index {i}"),
            dict(d) => {
                let bands = parse_opt_py_seq(
                    d.get_item("bands")?.as_ref(),
                    "chromosome 'bands' must be a sequence",
                    |j, bi| {
                        parse_item_variants!(
                            bi,
                            format!("invalid cytoband at chromosome {i}, band {j}"),
                            dict(bd) => Ok(Cytoband {
                                start: dict_req!(bd, "start", "cytoband dict requires 'start'"),
                                end: dict_req!(bd, "end", "cytoband dict requires 'end'"),
                                name: dict_opt!(bd, "name"),
                                color: dict_opt_color(bd, "color", cycle)?,
                            }),
                            ((start, end, col_s), (f64, f64, Option<String>)) => Ok(Cytoband {
                                start, end, name: None, color: opt_color(col_s.as_deref(), cycle)?,
                            }),
                        )
                    },
                )?;
                Ok(ChromosomeSpec {
                    name: dict_req!(d, "name", "chromosome dict requires 'name'"),
                    length: dict_req!(d, "length", "chromosome dict requires 'length'"),
                    color: dict_opt_color(d, "color", cycle)?,
                    bands,
                })
            },
            ((name, length), (String, f64)) => Ok(ChromosomeSpec::new(name, length)),
            ((name, length, col_s), (String, f64, Option<String>)) => Ok(ChromosomeSpec {
                name, length, color: opt_color(col_s.as_deref(), cycle)?, bands: Vec::new(),
            }),
        )
    })
}

fn parse_circos_tracks(
    tracks: Option<&Bound<'_, PyAny>>,
    cycle: &ColorCycle,
) -> PyResult<Vec<CircosTrackSpec>> {
    parse_opt_py_seq(tracks, "tracks must be a sequence of dicts", |i, item| {
        let dict = item
            .cast::<PyDict>()
            .map_err(|_| val_err(format!("circos track at index {i} must be a dict")))?;
        let kind_s = dict_opt!(dict, "kind" => String).unwrap_or_else(|| "scatter".to_string());
        let pts_obj = dict
            .get_item("points")?
            .ok_or_else(|| val_err("track dict requires 'points'"))?;
        let pts = parse_py_seq(&pts_obj, "track 'points' must be a sequence", |j, pi| {
            parse_item_variants!(
                pi,
                format!("invalid track point at track {i}, point {j}"),
                dict(pd) => Ok(CircosTrackPoint {
                    chrom_idx: dict_req!(pd, "chrom_idx", "track point dict requires 'chrom_idx'"),
                    pos: dict_req!(pd, "pos", "track point dict requires 'pos'"),
                    value: dict_req!(pd, "value", "track point dict requires 'value'"),
                    color: dict_opt_color(pd, "color", cycle)?,
                }),
                ((chrom_idx, pos, value), (usize, f64, f64)) => {
                    Ok(CircosTrackPoint::new(chrom_idx, pos, value))
                },
                ((chrom_idx, pos, value, col_s), (usize, f64, f64, Option<String>)) => {
                    Ok(CircosTrackPoint {
                        chrom_idx, pos, value, color: opt_color(col_s.as_deref(), cycle)?,
                    })
                },
            )
        })?;
        let mut tr = CircosTrackSpec::new(
            parse_circos_track_kind(&kind_s)?,
            dict_req!(dict, "r_inner", "track dict requires 'r_inner'"),
            dict_req!(dict, "r_outer", "track dict requires 'r_outer'"),
            pts,
        );
        tr.vmin = dict_opt!(dict, "vmin");
        tr.vmax = dict_opt!(dict, "vmax");
        tr.baseline = dict_opt!(dict, "baseline");
        tr.color = dict_opt_color(dict, "color", cycle)?;
        tr.label = dict_opt!(dict, "label");
        dict_assign!(dict, tr, {
            marker_size: "marker_size",
            bar_width_frac: "bar_width_frac",
            alpha: "alpha",
            show_ring_guides: "show_ring_guides",
        });
        Ok(tr)
    })
}

fn parse_circos_ribbons(
    ribbons: Option<&Bound<'_, PyAny>>,
    cycle: &ColorCycle,
) -> PyResult<Vec<SyntenyRibbon>> {
    parse_opt_py_seq(ribbons, "ribbons must be a sequence", |i, item| {
        parse_item_variants!(
            item,
            format!("invalid synteny ribbon at index {i}"),
            dict(d) => {
                let mut rib = SyntenyRibbon::new(
                    dict_req!(d, "src_chrom", "ribbon dict requires 'src_chrom'"),
                    dict_req!(d, "src_start", "ribbon dict requires 'src_start'"),
                    dict_req!(d, "src_end", "ribbon dict requires 'src_end'"),
                    dict_req!(d, "dst_chrom", "ribbon dict requires 'dst_chrom'"),
                    dict_req!(d, "dst_start", "ribbon dict requires 'dst_start'"),
                    dict_req!(d, "dst_end", "ribbon dict requires 'dst_end'"),
                );
                rib.color = dict_opt_color(d, "color", cycle)?;
                rib.alpha = dict_opt!(d, "alpha" => f32);
                dict_assign!(d, rib, { inverted: "inverted" });
                Ok(rib)
            },
            ((sc, ss, se, dc, ds, de), (usize, f64, f64, usize, f64, f64)) => {
                Ok(SyntenyRibbon::new(sc, ss, se, dc, ds, de))
            },
        )
    })
}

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
