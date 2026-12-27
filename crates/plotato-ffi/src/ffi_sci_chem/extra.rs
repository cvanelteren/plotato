use super::*;

/// Project a stereonet small circle around `(trend_deg, plunge_deg)` with half-angle
/// `half_angle_deg` onto `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`kind`, `color`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_stereonet_small_circle(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    trend_deg: f64,
    plunge_deg: f64,
    half_angle_deg: f64,
    kind: *const c_char,
    color: *const c_char,
    linewidth: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if !trend_deg.is_finite() || !plunge_deg.is_finite() || !half_angle_deg.is_finite() {
            return Err("trend_deg, plunge_deg, and half_angle_deg must be finite".to_string());
        }
        if linewidth.is_infinite() {
            return Err("linewidth must be finite or NaN".to_string());
        }
        let kind_str =
            unsafe { cstr_nonempty(kind, "kind") }?.unwrap_or_else(|| "schmidt".to_string());
        let parsed_kind = StereonetKind::from_name(&kind_str).map_err(|e| e.to_string())?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let mut cfg = StereonetPlanesConfig {
            kind: parsed_kind,
            color: parsed_color,
            ..StereonetPlanesConfig::default()
        };
        if !linewidth.is_nan() && linewidth > 0.0 {
            cfg.linewidth = linewidth;
        }
        apply_stereonet_small_circle(ax, trend_deg, plunge_deg, half_angle_deg, &cfg, &theme);
        Ok(())
    })
}

/// Draw a cubic EBSD Inverse Pole Figure (IPF) standard triangle `[001]-[101]-[111]` on `ax_idx`.
/// `dirs_xyz` is a flat array of length `3 * n` (`[x0, y0, z0, ...]`). `labels` may be `NULL`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`kind`, `color`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null string array pointer (`labels`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`dirs_xyz`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_ipf_triangle(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    dirs_xyz: *const f64,
    n: usize,
    kind: *const c_char,
    show_grid: i32,
    color_by_ipf: i32,
    color: *const c_char,
    marker_size: f64,
    labels: *const *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if marker_size.is_infinite() {
            return Err("marker_size must be finite or NaN".to_string());
        }
        let total = n
            .checked_mul(3)
            .ok_or_else(|| "ipf_triangle directions length overflow".to_string())?;
        let flat = unsafe { copy_f64_slice(dirs_xyz, total, "dirs_xyz") }?;
        let dirs: Vec<[f64; 3]> = flat.as_chunks::<3>().0.to_vec();
        let kind_str =
            unsafe { cstr_nonempty(kind, "kind") }?.unwrap_or_else(|| "wulff".to_string());
        let parsed_kind = StereonetKind::from_name(&kind_str).map_err(|e| e.to_string())?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let dir_labels = if labels.is_null() {
            None
        } else {
            Some(unsafe { copy_cstr_array(labels, n, "labels") }?)
        };

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let mut cfg = IpfTriangleConfig {
            kind: parsed_kind,
            show_grid: show_grid != 0,
            color_by_ipf: color_by_ipf != 0,
            color: parsed_color,
            direction_labels: dir_labels,
            ..IpfTriangleConfig::default()
        };
        if !marker_size.is_nan() && marker_size > 0.0 {
            cfg.markersize = marker_size;
        }
        apply_ipf_triangle(ax, &dirs, &cfg, &theme);
        Ok(())
    })
}

/// Plot hyperbolic geodesic arcs between point pairs in the Poincare unit disk on `ax_idx`.
/// `edges_xy` is a flat array of length `4 * n_edges` (`[x0, y0, x1, y1, ...]`).
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`color`, `label`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`edges_xy`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_poincare_geodesics(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    edges_xy: *const f64,
    n_edges: usize,
    color: *const c_char,
    linewidth: f64,
    alpha: f64,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if linewidth.is_infinite() {
            return Err("linewidth must be finite or NaN".to_string());
        }
        let parsed_alpha = parse_opt_alpha(alpha, 0.82)?;
        let total = n_edges
            .checked_mul(4)
            .ok_or_else(|| "poincare_geodesics edges length overflow".to_string())?;
        let flat = unsafe { copy_f64_slice(edges_xy, total, "edges_xy") }?;
        let edges: Vec<([f64; 2], [f64; 2])> = flat
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&[x0, y0, x1, y1]| ([x0, y0], [x1, y1]))
            .collect();
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let lbl_str = unsafe { cstr_nonempty(label, "label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let mut cfg = PoincareGeodesicConfig {
            color: parsed_color,
            alpha: parsed_alpha,
            label: lbl_str,
            ..PoincareGeodesicConfig::default()
        };
        if !linewidth.is_nan() && linewidth > 0.0 {
            cfg.linewidth = linewidth;
        }
        apply_poincare_geodesics(ax, &edges, &cfg, &theme);
        Ok(())
    })
}

/// Plot nodes `(x, y)` and optional labels in the Poincare unit disk on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`color`, `label`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null string array pointer (`labels`) must point to valid NUL-terminated UTF-8 C string pointers for its declared count.
/// - Any non-null input slice pointer (`x`, `y`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_poincare_nodes(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    n: usize,
    labels: *const *const c_char,
    color: *const c_char,
    marker_size: f64,
    scale_by_conformal: i32,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if marker_size.is_infinite() {
            return Err("marker_size must be finite or NaN".to_string());
        }
        let vx = unsafe { copy_f64_slice(x, n, "x") }?;
        let vy = unsafe { copy_f64_slice(y, n, "y") }?;
        let nodes: Vec<[f64; 2]> = vx.into_iter().zip(vy).map(|(a, b)| [a, b]).collect();
        let node_labels = if labels.is_null() {
            Vec::new()
        } else {
            unsafe { copy_cstr_array(labels, n, "labels") }?
        };
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let lbl_str = unsafe { cstr_nonempty(label, "label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let mut cfg = PoincareNodesConfig {
            color: parsed_color,
            scale_by_conformal_factor: scale_by_conformal != 0,
            show_labels: !node_labels.is_empty(),
            label: lbl_str,
            ..PoincareNodesConfig::default()
        };
        if !marker_size.is_nan() && marker_size > 0.0 {
            cfg.marker_size = marker_size;
        }
        apply_poincare_nodes(ax, &nodes, &node_labels, &cfg, &theme);
        Ok(())
    })
}

/// Plot a projected 3D path `(a, b, c, d)` inside a quaternary tetrahedron on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`color`, `label`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`a`, `b`, `c`, `d`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_quaternary_line(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    a: *const f64,
    b: *const f64,
    c: *const f64,
    d: *const f64,
    n: usize,
    azim_deg: f64,
    elev_deg: f64,
    color: *const c_char,
    linewidth: f64,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if azim_deg.is_infinite() || elev_deg.is_infinite() || linewidth.is_infinite() {
            return Err("quaternary line numeric options must be finite or NaN".to_string());
        }
        let va = unsafe { copy_f64_slice(a, n, "a") }?;
        let vb = unsafe { copy_f64_slice(b, n, "b") }?;
        let vc = unsafe { copy_f64_slice(c, n, "c") }?;
        let vd = unsafe { copy_f64_slice(d, n, "d") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let lbl_str = unsafe { cstr_nonempty(label, "label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let cfg = QuaternaryLineConfig {
            azim_deg: if azim_deg.is_nan() {
                DEFAULT_AZIM_DEG
            } else {
                azim_deg
            },
            elev_deg: if elev_deg.is_nan() {
                DEFAULT_ELEV_DEG
            } else {
                elev_deg
            },
            color: parsed_color,
            linewidth: if linewidth.is_nan() || linewidth <= 0.0 {
                1.5
            } else {
                linewidth
            },
            label: lbl_str,
            ..QuaternaryLineConfig::default()
        };
        apply_quaternary_line(ax, &va, &vb, &vc, &vd, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Chemistry & Spectroscopy (remaining 4)
// ---------------------------------------------------------------------------

/// Plot a reaction coordinate / Jablonski energy-level diagram from a JSON specification on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`spec_json`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_energy_diagram(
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

        let parse_state = |sv: &mini_json::Value| -> Result<EnergyState, String> {
            let label = sv
                .get("label")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let energy = sv
                .get("energy")
                .and_then(|v| v.as_f64())
                .ok_or_else(|| "energy_diagram state missing numeric `energy`".to_string())?;
            let position = sv.get("position").and_then(|v| v.as_f64());
            let color = json_opt_color(sv.get("color"), ax, &theme)?;
            let sublabel = sv
                .get("sublabel")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let is_transition_state = sv
                .get("is_transition_state")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            Ok(EnergyState {
                label,
                energy,
                position,
                color,
                sublabel,
                is_transition_state,
            })
        };

        let mut pathways = Vec::new();
        if let Some(p_arr) = root.get("pathways").and_then(|v| v.as_array()) {
            for pv in p_arr {
                let s_arr = pv
                    .get("states")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| "energy_diagram pathway missing `states` array".to_string())?;
                let mut states = Vec::with_capacity(s_arr.len());
                for sv in s_arr {
                    states.push(parse_state(sv)?);
                }
                let name = pv
                    .get("name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let color = json_opt_color(pv.get("color"), ax, &theme)?;
                let linestyle = match pv.get("linestyle").and_then(|v| v.as_str()) {
                    Some(ls) if !ls.is_empty() => LineStyle::from_str_spec(ls)
                        .ok_or_else(|| format!("unknown linestyle: {ls}"))?,
                    _ => LineStyle::Dashed,
                };
                pathways.push(EnergyPathway {
                    name,
                    states,
                    color,
                    linestyle,
                });
            }
        } else if let Some(s_arr) = root.get("states").and_then(|v| v.as_array()) {
            let mut states = Vec::with_capacity(s_arr.len());
            for sv in s_arr {
                states.push(parse_state(sv)?);
            }
            pathways.push(EnergyPathway {
                name: None,
                states,
                color: None,
                linestyle: LineStyle::Dashed,
            });
        } else {
            return Err("energy_diagram JSON must contain `pathways` or `states`".to_string());
        }

        let mut cfg = EnergyDiagramConfig::default();
        if let Some(cs) = root.get("connector_style").and_then(|v| v.as_str()) {
            cfg.connector_style = ConnectorStyle::from_name(cs).map_err(|e| e.to_string())?;
        }
        if let Some(lw) = root.get("level_width").and_then(|v| v.as_f64())
            && lw > 0.0
        {
            cfg.level_width = lw;
        }
        if let Some(b) = root.get("show_values").and_then(|v| v.as_bool()) {
            cfg.show_values = b;
        }
        if let Some(b) = root.get("show_labels").and_then(|v| v.as_bool()) {
            cfg.show_labels = b;
        }
        if let Some(b) = root.get("show_zero_line").and_then(|v| v.as_bool()) {
            cfg.show_zero_line = b;
        }
        if let Some(b) = root.get("show_legend").and_then(|v| v.as_bool()) {
            cfg.show_legend = b;
        }
        if let Some(u) = root.get("units") {
            if u.is_null() {
                cfg.units = None;
            } else if let Some(s) = u.as_str() {
                cfg.units = if s.is_empty() {
                    None
                } else {
                    Some(s.to_string())
                };
            }
        }
        if let Some(el) = root.get("energy_label").and_then(|v| v.as_str())
            && !el.is_empty()
        {
            cfg.energy_label = el.to_string();
        }
        if let Some(es) = root.get("energy_symbol").and_then(|v| v.as_str())
            && !es.is_empty()
        {
            cfg.energy_symbol = es.to_string();
        }
        if let Some(b_arr) = root.get("brackets").and_then(|v| v.as_array()) {
            for bv in b_arr {
                let from_state = bv
                    .get("from_state")
                    .and_then(|v| v.as_usize())
                    .ok_or_else(|| "energy_diagram bracket missing `from_state`".to_string())?;
                let to_state = bv
                    .get("to_state")
                    .and_then(|v| v.as_usize())
                    .ok_or_else(|| "energy_diagram bracket missing `to_state`".to_string())?;
                let pathway = bv.get("pathway").and_then(|v| v.as_usize()).unwrap_or(0);
                let label = bv
                    .get("label")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let x_offset = bv.get("x_offset").and_then(|v| v.as_f64()).unwrap_or(0.0);
                cfg.brackets.push(EnergyBracket {
                    from_state,
                    to_state,
                    pathway,
                    label,
                    x_offset,
                });
            }
        }

        apply_energy_diagram(ax, &pathways, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot a head-to-tail mass-spectrometry mirror plot on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`query_label`, `ref_label`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`query_mz`, `query_int`, `ref_mz`, `ref_int`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_ms_mirror(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    query_mz: *const f64,
    query_int: *const f64,
    n_query: usize,
    ref_mz: *const f64,
    ref_int: *const f64,
    n_ref: usize,
    mz_tolerance: f64,
    show_cosine_badge: i32,
    show_peak_labels: i32,
    query_label: *const c_char,
    ref_label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if mz_tolerance.is_infinite() {
            return Err("mz_tolerance must be finite or NaN".to_string());
        }
        let qmz = unsafe { copy_f64_slice(query_mz, n_query, "query_mz") }?;
        let qi = unsafe { copy_f64_slice(query_int, n_query, "query_int") }?;
        let rmz = unsafe { copy_f64_slice(ref_mz, n_ref, "ref_mz") }?;
        let ri = unsafe { copy_f64_slice(ref_int, n_ref, "ref_int") }?;
        let qlbl = unsafe { cstr_nonempty(query_label, "query_label") }?;
        let rlbl = unsafe { cstr_nonempty(ref_label, "ref_label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = MsMirrorConfig {
            show_cosine_badge: show_cosine_badge != 0,
            show_peak_labels: show_peak_labels != 0,
            query_label: qlbl,
            ref_label: rlbl,
            ..MsMirrorConfig::default()
        };
        if !mz_tolerance.is_nan() && mz_tolerance > 0.0 {
            cfg.mz_tolerance = mz_tolerance;
        }
        apply_ms_mirror(ax, &qmz, &qi, &rmz, &ri, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot EIS Bode magnitude (`|Z|` vs frequency) on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`color`, `label`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`frequencies`, `z_real`, `z_imag`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_bode_magnitude(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    frequencies: *const f64,
    z_real: *const f64,
    z_imag: *const f64,
    n: usize,
    color: *const c_char,
    linewidth: f64,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if linewidth.is_infinite() {
            return Err("linewidth must be finite or NaN".to_string());
        }
        let freqs = unsafe { copy_f64_slice(frequencies, n, "frequencies") }?;
        let zr = unsafe { copy_f64_slice(z_real, n, "z_real") }?;
        let zi = unsafe { copy_f64_slice(z_imag, n, "z_imag") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let lbl_str = unsafe { cstr_nonempty(label, "label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let mut cfg = BodeConfig {
            color: parsed_color,
            label: lbl_str,
            ..BodeConfig::default()
        };
        if !linewidth.is_nan() && linewidth > 0.0 {
            cfg.linewidth = linewidth;
        }
        apply_bode_magnitude(ax, &freqs, &zr, &zi, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot EIS Bode phase angle (`phase` vs frequency) on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`color`, `label`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`frequencies`, `z_real`, `z_imag`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_bode_phase(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    frequencies: *const f64,
    z_real: *const f64,
    z_imag: *const f64,
    n: usize,
    negate_phase: i32,
    show_45deg_line: i32,
    color: *const c_char,
    linewidth: f64,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if linewidth.is_infinite() {
            return Err("linewidth must be finite or NaN".to_string());
        }
        let freqs = unsafe { copy_f64_slice(frequencies, n, "frequencies") }?;
        let zr = unsafe { copy_f64_slice(z_real, n, "z_real") }?;
        let zi = unsafe { copy_f64_slice(z_imag, n, "z_imag") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let lbl_str = unsafe { cstr_nonempty(label, "label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let mut cfg = BodeConfig {
            color: parsed_color,
            label: lbl_str,
            negate_phase: negate_phase != 0,
            show_45deg_line: show_45deg_line != 0,
            ..BodeConfig::default()
        };
        if !linewidth.is_nan() && linewidth > 0.0 {
            cfg.linewidth = linewidth;
        }
        apply_bode_phase(ax, &freqs, &zr, &zi, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

#[cfg(test)]
mod broken_axes_tests {
    use super::*;
    use crate::{plotato_figure_free, plotato_figure_new, plotato_last_error};
    use std::ffi::CStr;

    fn last_error_string() -> String {
        let ptr = plotato_last_error();
        if ptr.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }
    }

    #[test]
    fn broken_axes_rejects_duplicate_and_unknown_ids_without_partial_mutation() {
        let fig = plotato_figure_new(1, 2, 8.0, 3.0, 96.0);
        assert!(!fig.is_null());

        let before_json = unsafe { &*fig }
            .spec
            .to_json()
            .expect("serialize figure before broken axes");

        // Valid ID followed by unknown ID must fail and leave figure completely unmodified
        let unknown_ids = [0_u32, 99_u32];
        let seg_lo = [0.0, 90.0];
        let seg_hi = [10.0, 100.0];
        let rc_unknown = unsafe {
            plotato_configure_broken_axes(
                fig,
                unknown_ids.as_ptr(),
                seg_lo.as_ptr(),
                seg_hi.as_ptr(),
                2,
                0,
                8.0,
                1,
            )
        };
        assert_eq!(rc_unknown, -1);
        assert!(last_error_string().contains("unknown axes index 99"));
        let after_unknown_json = unsafe { &*fig }.spec.to_json().unwrap();
        assert_eq!(before_json, after_unknown_json);

        // Duplicate IDs must fail and leave figure completely unmodified
        let dup_ids = [0_u32, 0_u32];
        let rc_dup = unsafe {
            plotato_configure_broken_axes(
                fig,
                dup_ids.as_ptr(),
                seg_lo.as_ptr(),
                seg_hi.as_ptr(),
                2,
                0,
                8.0,
                1,
            )
        };
        assert_eq!(rc_dup, -1);
        assert!(last_error_string().contains("duplicate axes id 0 in broken axes"));
        let after_dup_json = unsafe { &*fig }.spec.to_json().unwrap();
        assert_eq!(before_json, after_dup_json);

        // Valid distinct IDs succeed and apply segment limits and width ratios
        let valid_ids = [0_u32, 1_u32];
        let rc_ok = unsafe {
            plotato_configure_broken_axes(
                fig,
                valid_ids.as_ptr(),
                seg_lo.as_ptr(),
                seg_hi.as_ptr(),
                2,
                0,
                8.0,
                1,
            )
        };
        assert_eq!(rc_ok, 0);
        let spec = &unsafe { &*fig }.spec;
        assert_eq!(spec.axes[0].config.xlim, Some((0.0, 10.0)));
        assert_eq!(spec.axes[1].config.xlim, Some((90.0, 100.0)));
        assert_eq!(spec.grid.width_ratios.len(), 2);

        unsafe { plotato_figure_free(fig) };
    }
}
