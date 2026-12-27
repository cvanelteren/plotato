use super::*;

/// Plot an oncology RECIST waterfall chart of best tumor-size change on `ax_idx`.
/// `responses` may be `NULL` (auto-inferred from `change_pct`) or an array of `n` strings.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null string array pointer (`patient_ids`, `responses`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`change_pct`) must point to readable memory covering its corresponding length/dimension count.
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
        let fig = unsafe { with_fig_mut(fig) }?;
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
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`spec_json`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_swimmer(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    spec_json: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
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
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`spec_json`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_oncoprint(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    spec_json: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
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
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null string array pointer (`labels`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`phi`, `psi`) must point to readable memory covering its corresponding length/dimension count.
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
        let fig = unsafe { with_fig_mut(fig) }?;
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
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`spec_json`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_circos_ideogram(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    spec_json: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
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
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`gate_name`, `plot_mode`, `gate_color`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`x`, `y`, `gate_x`, `gate_y`) must point to readable memory covering its corresponding length/dimension count.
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
        let fig = unsafe { with_fig_mut(fig) }?;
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
