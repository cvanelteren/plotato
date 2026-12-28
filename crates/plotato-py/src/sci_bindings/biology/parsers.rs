use super::super::*;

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

pub(super) fn parse_seq_alphabet(obj: Option<&Bound<'_, PyAny>>) -> PyResult<SeqAlphabet> {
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

pub(super) fn parse_logicle_params_obj(
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<LogicleParams>> {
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

pub(super) fn parse_stat_brackets(brackets: &Bound<'_, PyAny>) -> PyResult<Vec<StatBracket>> {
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

pub(super) fn parse_km_groups(
    groups: &Bound<'_, PyAny>,
    cycle: &ColorCycle,
) -> PyResult<Vec<KmGroupInput>> {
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

pub(super) fn parse_dose_curves(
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

pub(super) fn parse_exons(exons: &Bound<'_, PyAny>) -> PyResult<Vec<Exon>> {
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

pub(super) fn parse_splice_junctions(
    junctions: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<SpliceJunction>> {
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

pub(super) fn parse_clade_highlights(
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

pub(super) fn parse_swimmer_patients(patients: &Bound<'_, PyAny>) -> PyResult<Vec<SwimmerPatient>> {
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

pub(super) fn parse_oncoprint_alterations(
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

pub(super) fn parse_circos_chroms(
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

pub(super) fn parse_circos_tracks(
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

pub(super) fn parse_circos_ribbons(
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
