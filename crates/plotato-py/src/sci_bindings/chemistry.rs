use super::*;

fn parse_molecule_placement(obj: Option<&Bound<'_, PyAny>>) -> PyResult<MoleculePlacement> {
    let Some(obj) = obj.filter(|o| !o.is_none()) else {
        return Ok(MoleculePlacement::Direct);
    };
    if let Ok(s) = obj.extract::<String>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "direct" => Ok(MoleculePlacement::Direct),
            _ => Err(val_err(format!(
                "unknown molecule placement string: {s} (use 'direct', dict, or tuple)"
            ))),
        };
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let kind = dict_opt!(dict, "kind" => String).unwrap_or_else(|| "direct".to_string());
        return match kind.trim().to_ascii_lowercase().as_str() {
            "direct" => Ok(MoleculePlacement::Direct),
            "data_box" | "databox" | "box" => Ok(MoleculePlacement::DataBox {
                x: dict_req!(dict, "x", "data_box placement requires 'x'"),
                y: dict_req!(dict, "y", "data_box placement requires 'y'"),
                width: dict_req!(dict, "width", "data_box placement requires 'width'"),
                height: dict_req!(dict, "height", "data_box placement requires 'height'"),
            }),
            "axes_inset" | "axesinset" | "inset" => Ok(MoleculePlacement::AxesInset {
                bounds_frac: dict_req!(
                    dict,
                    ["bounds_frac", "bounds"],
                    "axes_inset placement requires 'bounds_frac'"
                ),
            }),
            other => Err(val_err(format!("unknown molecule placement kind: {other}"))),
        };
    }
    if let Ok(tup) = obj.cast::<PyTuple>()
        && tup.len() >= 1
    {
        let kind: String = tup.get_item(0)?.extract()?;
        let extract_rect = |err: &str| -> PyResult<[f64; 4]> {
            match tup.len() {
                2 => Ok(tup.get_item(1)?.extract::<[f64; 4]>()?),
                5 => Ok([
                    tup.get_item(1)?.extract()?,
                    tup.get_item(2)?.extract()?,
                    tup.get_item(3)?.extract()?,
                    tup.get_item(4)?.extract()?,
                ]),
                _ => Err(val_err(err)),
            }
        };
        return match kind.trim().to_ascii_lowercase().as_str() {
            "direct" => Ok(MoleculePlacement::Direct),
            "data_box" | "databox" | "box" => {
                let [x, y, width, height] =
                    extract_rect("data_box tuple must be ('data_box', x, y, width, height)")?;
                Ok(MoleculePlacement::DataBox {
                    x,
                    y,
                    width,
                    height,
                })
            }
            "axes_inset" | "axesinset" | "inset" => Ok(MoleculePlacement::AxesInset {
                bounds_frac: extract_rect(
                    "axes_inset tuple must be ('axes_inset', [x0, y0, width, height])",
                )?,
            }),
            other => Err(val_err(format!("unknown molecule placement kind: {other}"))),
        };
    }
    Err(val_err(
        "placement must be None, 'direct', a dict, or a tuple",
    ))
}

fn parse_energy_state(item: &Bound<'_, PyAny>, cycle: &ColorCycle) -> PyResult<EnergyState> {
    parse_item_variants!(
        item,
        "energy state must be a dict {label, energy, ...} or tuple (label, energy[, is_ts])",
        dict(d) => {
            let mut st = EnergyState::new(
                dict_opt!(d, "label" => String).unwrap_or_default(),
                dict_req!(d, "energy" => f64, "energy state dict requires 'energy'"),
            );
            st.position = dict_opt!(d, "position");
            st.color = dict_opt_color(d, "color", cycle)?;
            st.sublabel = dict_opt!(d, "sublabel");
            dict_assign!(d, st, { is_transition_state: ["is_transition_state", "ts"] });
            Ok(st)
        },
        ((label, energy), (String, f64)) => Ok(EnergyState::new(label, energy)),
        ((label, energy, is_ts), (String, f64, bool)) => {
            Ok(EnergyState::new(label, energy).as_transition_state(is_ts))
        },
    )
}

fn parse_energy_pathways(
    pathways: &Bound<'_, PyAny>,
    cycle: &ColorCycle,
) -> PyResult<Vec<EnergyPathway>> {
    let seq = pathways
        .cast::<PySequence>()
        .map_err(|_| val_err("pathways must be a sequence"))?;
    if seq.len()? == 0 {
        return Ok(Vec::new());
    }
    let first = seq.get_item(0)?;
    let is_single = if let Ok(dict) = first.cast::<PyDict>() {
        dict.contains("energy")? && !dict.contains("states")?
    } else {
        first.extract::<(String, f64)>().is_ok() || first.extract::<(String, f64, bool)>().is_ok()
    };
    if is_single {
        let states = parse_py_seq(pathways, "pathways must be a sequence", |_, item| {
            parse_energy_state(item, cycle)
        })?;
        return Ok(vec![EnergyPathway::new(states)]);
    }
    parse_py_seq(pathways, "pathways must be a sequence", |i, item| {
        if let Ok(dict) = item.cast::<PyDict>() {
            let states_obj = dict
                .get_item("states")?
                .ok_or_else(|| val_err("pathway dict must contain 'states'"))?;
            let states = parse_py_seq(
                &states_obj,
                "pathway 'states' must be a sequence",
                |_, s| parse_energy_state(s, cycle),
            )?;
            let mut pw = EnergyPathway::new(states);
            pw.name = dict_opt!(dict, "name");
            pw.color = dict_opt_color(dict, "color", cycle)?;
            if let Some(ls) = dict_opt!(dict, "linestyle" => String) {
                pw.linestyle = parse_linestyle(&ls)?;
            }
            Ok(pw)
        } else if item.is_instance_of::<PySequence>() {
            let states = parse_py_seq(item, "pathway 'states' must be a sequence", |_, s| {
                parse_energy_state(s, cycle)
            })?;
            Ok(EnergyPathway::new(states))
        } else {
            Err(val_err(format!("invalid pathway at index {i}")))
        }
    })
}

fn parse_energy_brackets(brackets: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<EnergyBracket>> {
    parse_opt_py_seq(brackets, "brackets must be a sequence", |i, item| {
        parse_item_variants!(
            item,
            format!("invalid energy bracket at index {i}"),
            dict(d) => {
                let mut br = EnergyBracket::new(
                    dict_req!(d, ["from_state", "from"], "bracket dict requires 'from_state'"),
                    dict_req!(d, ["to_state", "to"], "bracket dict requires 'to_state'"),
                );
                dict_assign!(d, br, { pathway: "pathway", x_offset: "x_offset" });
                br.label = dict_opt!(d, "label");
                Ok(br)
            },
            ((from_state, to_state), (usize, usize)) => Ok(EnergyBracket::new(from_state, to_state)),
            ((from_state, to_state, label), (usize, usize, Option<String>)) => {
                let mut br = EnergyBracket::new(from_state, to_state);
                br.label = label;
                Ok(br)
            },
        )
    })
}

fn parse_nmr_integrals(integrals: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<NmrIntegralRegion>> {
    parse_opt_py_seq(integrals, "integrals must be a sequence", |i, item| {
        parse_item_variants!(
            item,
            format!("invalid NMR integral at index {i}"),
            dict(d) => Ok(NmrIntegralRegion {
                lo_ppm: dict_req!(d, ["lo_ppm", "lo"], "integral dict requires 'lo_ppm'"),
                hi_ppm: dict_req!(d, ["hi_ppm", "hi"], "integral dict requires 'hi_ppm'"),
                label: dict_opt!(d, "label"),
            }),
            ((lo, hi), (f64, f64)) => Ok(NmrIntegralRegion::new(lo, hi)),
            ((lo_ppm, hi_ppm, label), (f64, f64, Option<String>)) => {
                Ok(NmrIntegralRegion { lo_ppm, hi_ppm, label })
            },
        )
    })
}

fn parse_nmr_multiplets(multiplets: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<NmrMultipletTree>> {
    parse_opt_py_seq(multiplets, "multiplets must be a sequence", |i, item| {
        parse_item_variants!(
            item,
            format!("invalid NMR multiplet at index {i}"),
            dict(d) => {
                let j_obj = d
                    .get_item("couplings_hz")?
                    .ok_or_else(|| val_err("multiplet dict requires 'couplings_hz'"))?;
                Ok(NmrMultipletTree {
                    center_ppm: dict_req!(d, "center_ppm", "multiplet dict requires 'center_ppm'"),
                    couplings_hz: extract_1d_f64(&j_obj)?,
                    spectrometer_mhz: dict_opt!(d, "spectrometer_mhz" => f64).unwrap_or(400.0),
                    label: dict_opt!(d, "label"),
                })
            },
            ((c, j, mhz), (f64, Vec<f64>, f64)) => Ok(NmrMultipletTree::new(c, j, mhz)),
            ((center_ppm, couplings_hz, spectrometer_mhz, label), (f64, Vec<f64>, f64, Option<String>)) => {
                Ok(NmrMultipletTree { center_ppm, couplings_hz, spectrometer_mhz, label })
            },
        )
    })
}

fn parse_ir_bands(
    functional_groups: Option<&Bound<'_, PyAny>>,
    cycle: &ColorCycle,
) -> PyResult<Option<Vec<IrBandRegion>>> {
    let Some(obj) = functional_groups.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    parse_py_seq(obj, "functional_groups must be a sequence", |i, item| {
        parse_item_variants!(
            item,
            format!("invalid IR functional group band at index {i}"),
            dict(d) => Ok(IrBandRegion::new(
                dict_req!(d, ["lo_cm1", "lo"] => f64, "IR band dict requires 'lo_cm1'"),
                dict_req!(d, ["hi_cm1", "hi"] => f64, "IR band dict requires 'hi_cm1'"),
                dict_opt!(d, "label" => String).unwrap_or_default(),
                dict_opt_color(d, "color", cycle)?,
            )),
            ((lo, hi, lbl), (f64, f64, String)) => Ok(IrBandRegion::new(lo, hi, lbl, None)),
            ((lo, hi, lbl, col), (f64, f64, String, Option<String>)) => {
                Ok(IrBandRegion::new(lo, hi, lbl, opt_color(col.as_deref(), cycle)?))
            },
        )
    })
    .map(Some)
}

fn parse_ms_neutral_losses(losses: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<MsNeutralLoss>> {
    parse_opt_py_seq(losses, "neutral_losses must be a sequence", |i, item| {
        parse_item_variants!(
            item,
            format!("invalid neutral_loss at index {i}"),
            dict(d) => {
                let mut nl = MsNeutralLoss::new(
                    dict_req!(d, "from_mz", "neutral_loss requires 'from_mz'"),
                    dict_req!(d, "to_mz", "neutral_loss requires 'to_mz'"),
                );
                nl.label = dict_opt!(d, "label");
                dict_assign!(d, nl, { on_query: "on_query" });
                Ok(nl)
            },
            ((from_mz, to_mz), (f64, f64)) => Ok(MsNeutralLoss::new(from_mz, to_mz)),
            ((from_mz, to_mz, label), (f64, f64, Option<String>)) => {
                let mut nl = MsNeutralLoss::new(from_mz, to_mz);
                nl.label = label;
                Ok(nl)
            },
        )
    })
}

fn parse_molecule2d(
    atoms: Option<&Bound<'_, PyAny>>,
    bonds: Option<&Bound<'_, PyAny>>,
    preset: Option<&str>,
    name: Option<String>,
    formula: Option<String>,
) -> PyResult<Molecule2D> {
    let mut mol = if let Some(p) = preset {
        match p.trim().to_ascii_lowercase().as_str() {
            "water" | "h2o" => Molecule2D::water(),
            "benzene" | "c6h6" => Molecule2D::benzene(),
            "caffeine" => Molecule2D::caffeine(),
            "aspirin" => Molecule2D::aspirin(),
            other => {
                return Err(val_err(format!(
                    "unknown molecule preset: {other} (expected 'water', 'benzene', 'caffeine', or 'aspirin')"
                )));
            }
        }
    } else {
        let atoms_obj = atoms
            .filter(|o| !o.is_none())
            .ok_or_else(|| val_err("either 'preset' or 'atoms' must be provided"))?;
        let parsed_atoms = parse_py_seq(atoms_obj, "atoms must be a sequence", |i, item| {
            parse_item_variants!(
                item,
                format!("invalid atom at index {i}: expected (element, x, y) or dict"),
                dict(d) => {
                    let mut atom = Atom2D::new(
                        dict_req!(d, "element" => String, "atom dict requires 'element'"),
                        dict_req!(d, "x", "atom dict requires 'x'"),
                        dict_req!(d, "y", "atom dict requires 'y'"),
                    );
                    atom.label = dict_opt!(d, "label");
                    atom.show_label = dict_opt!(d, "show_label");
                    dict_assign!(d, atom, { charge: "charge", explicit_hydrogens: "explicit_hydrogens" });
                    Ok(atom)
                },
                ((elem, x, y), (String, f64, f64)) => Ok(Atom2D::new(elem, x, y)),
            )
        })?;
        let parsed_bonds = parse_opt_py_seq(bonds, "bonds must be a sequence", |i, item| {
            parse_item_variants!(
                item,
                format!("invalid bond at index {i}: expected (from, to[, order]) or dict"),
                dict(d) => {
                    let order_s = dict_opt!(d, "order" => String).unwrap_or_else(|| "single".to_string());
                    Ok(Bond2D::new(
                        dict_req!(d, ["from", "src"], "bond dict requires 'from'"),
                        dict_req!(d, ["to", "dst"], "bond dict requires 'to'"),
                        BondOrder::from_name(&order_s).map_err(core_err)?,
                    ))
                },
                ((from, to), (usize, usize)) => Ok(Bond2D::new(from, to, BondOrder::Single)),
                ((from, to, order_s), (usize, usize, String)) => {
                    Ok(Bond2D::new(from, to, BondOrder::from_name(&order_s).map_err(core_err)?))
                },
                ((from, to, n), (usize, usize, u8)) => {
                    let order = match n {
                        1 => BondOrder::Single,
                        2 => BondOrder::Double,
                        3 => BondOrder::Triple,
                        _ => return Err(val_err(format!("unsupported numeric bond order: {n}"))),
                    };
                    Ok(Bond2D::new(from, to, order))
                },
            )
        })?;
        Molecule2D::new(parsed_atoms, parsed_bonds)
    };
    if let Some(n) = name {
        mol.name = Some(n);
    }
    if let Some(f) = formula {
        mol.formula = Some(f);
    }
    Ok(mol)
}

fn lever_rule_to_pydict(py: Python<'_>, res: &LeverRuleResult) -> PyResult<Py<PyAny>> {
    py_dict_obj!(py, {
        "f_alpha" => res.f_alpha, "f_beta" => res.f_beta, "on_segment" => res.on_segment,
        "off_line_distance" => res.off_line_distance, "alpha_xy" => res.alpha_xy,
        "beta_xy" => res.beta_xy, "overall_xy" => res.overall_xy,
    })
}

impl FigureHandle {
    // ------------------------------------------------------------------------
    // Chemistry & Spectroscopy
    // ------------------------------------------------------------------------

    sci_cfg_fn! {
        fn sci_add_energy_diagram(
            &mut self, axes_id: usize, pathways: &Bound<'_, PyAny>,
        ) -> ();
        pre { let parsed_pathways = parse_energy_pathways(pathways, &cycle)?; }
        cfg EnergyDiagramConfig(cycle) [
            brackets: Option<&Bound<'_, PyAny>> => parse_energy_brackets(brackets)?,
            @enum(ConnectorStyle) connector_style,
            (level_width, level_linewidth, connector_linewidth): f64,
            connector_alpha: f32, smooth_samples: usize,
            (show_values, show_labels): bool, value_decimals: usize, show_sign: bool,
            units: Option<String>, @str(energy_label, energy_symbol),
            (label_fontsize, value_fontsize, bracket_fontsize): f64,
            @color bracket_color, (bracket_linewidth, bracket_head_size): f64,
            (show_zero_line, show_transition_state_dagger, show_legend, clean_axes): bool,
            zorder: Option<i32>,
        ]
        |ax, cfg, theme| { apply_energy_diagram(ax, &parsed_pathways, &cfg, &theme).map_err(core_err) }
    }

    sci_cfg_fn! {
        fn sci_add_nmr_spectrum(
            &mut self, py: Python<'_>, axes_id: usize,
            ppm: &Bound<'_, PyAny>, intensity: &Bound<'_, PyAny>,
        ) -> Py<PyAny>;
        pre { let (ppm_v, int_v) = (extract_1d_f64(ppm)?, extract_1d_f64(intensity)?); }
        cfg NmrSpectrumConfig(cycle, defaults) [
            @color color, linewidth: f64, (invert_x, auto_pick_peaks): bool,
            (peak_prominence, peak_min_distance_ppm): Option<f64>,
            (max_peaks, peak_label_decimals): usize, peak_label_fontsize: f64, @color peak_color,
            integrals: Option<&Bound<'_, PyAny>> => parse_nmr_integrals(integrals)?,
            integral_reference_area: Option<f64>, @color integral_color,
            (integral_linewidth, integral_y_offset_frac, integral_height_frac): f64,
            multiplets: Option<&Bound<'_, PyAny>> => parse_nmr_multiplets(multiplets)?,
            @color multiplet_color, multiplet_linewidth: f64, show_baseline: bool,
            label: Option<String>, @or_def(xlabel, ylabel), zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let res = apply_nmr_spectrum(ax, &ppm_v, &int_v, &cfg, &theme).map_err(core_err)?;
            py_dict_obj!(py, {
                "peak_indices" => res.peak_indices,
                "peak_label_ppm" => res.peak_label_ppm,
                "integrals" => res.integrals,
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_ir_spectrum(
            &mut self, py: Python<'_>, axes_id: usize,
            wavenumber_cm1: &Bound<'_, PyAny>, response: &Bound<'_, PyAny>,
        ) -> Py<PyAny>;
        pre { let (wn, resp) = (extract_1d_f64(wavenumber_cm1)?, extract_1d_f64(response)?); }
        cfg IrSpectrumConfig(cycle, defaults) [
            @enum(IrMode) mode, @color color, linewidth: f64,
            (invert_x, show_functional_groups): bool,
            functional_groups: Option<&Bound<'_, PyAny>> => parse_ir_bands(functional_groups, &cycle)?,
            band_alpha: f32, auto_pick_peaks: bool,
            (peak_prominence, peak_min_distance_cm1): Option<f64>,
            max_peaks: usize, peak_label_fontsize: f64, @color peak_color,
            label: Option<String>, @or_def xlabel, ylabel: Option<String>, zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let res = apply_ir_spectrum(ax, &wn, &resp, &cfg, &theme).map_err(core_err)?;
            py_dict_obj!(py, {
                "peak_indices" => res.peak_indices,
                "peak_label_cm1" => res.peak_label_cm1,
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_ms_mirror(
            &mut self, py: Python<'_>, axes_id: usize,
            query_mz: &Bound<'_, PyAny>, query_int: &Bound<'_, PyAny>,
            ref_mz: &Bound<'_, PyAny>, ref_int: &Bound<'_, PyAny>,
        ) -> Py<PyAny>;
        pre {
            let (qmz, qint, rmz, rint) = (
                extract_1d_f64(query_mz)?, extract_1d_f64(query_int)?,
                extract_1d_f64(ref_mz)?, extract_1d_f64(ref_int)?,
            );
        }
        cfg MsMirrorConfig(cycle, defaults) [
            mz_tolerance: f64,
            @color(query_matched_color, query_unmatched_color, ref_matched_color, ref_unmatched_color),
            (matched_linewidth, unmatched_linewidth): f64, unmatched_alpha: f32,
            (show_cosine_badge, show_peak_labels): bool, max_labels_per_side: usize,
            min_label_rel_intensity: f64, peak_label_decimals: usize, peak_label_fontsize: f64,
            neutral_losses: Option<&Bound<'_, PyAny>> => parse_ms_neutral_losses(neutral_losses)?,
            @color neutral_loss_color,
            @or_def(query_label, ref_label, unmatched_label, xlabel, ylabel),
            zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let res = apply_ms_mirror(ax, &qmz, &qint, &rmz, &rint, &cfg, &theme).map_err(core_err)?;
            py_dict_obj!(py, {
                "cosine_similarity" => res.cosine_similarity,
                "matched_peaks" => py_dict_list!(py, res.matched_peaks, |m| {
                    "query_idx" => m.query_idx, "ref_idx" => m.ref_idx,
                    "query_mz" => m.query_mz, "ref_mz" => m.ref_mz, "mz_error" => m.mz_error,
                }),
                "n_query_peaks" => res.n_query_peaks,
                "n_ref_peaks" => res.n_ref_peaks,
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_cyclic_voltammetry(
            &mut self, py: Python<'_>, axes_id: usize,
            potential: &Bound<'_, PyAny>, current: &Bound<'_, PyAny>,
        ) -> Py<PyAny>;
        pre { let (pot, cur) = (extract_1d_f64(potential)?, extract_1d_f64(current)?); }
        cfg CyclicVoltammetryConfig(cycle) [
            @enum(CvConvention) convention, cathodic_positive: bool,
            @color color, linewidth: f64, alpha: f32, label: Option<String>,
            n_arrows_per_sweep: usize, @1d_opt arrow_positions, arrow_size: f64,
            (annotate_peaks, show_e_half, show_zero_line, show_summary_badge): bool,
            @str(potential_unit, current_unit), reference_electrode: Option<String>,
            label_fontsize: f64, zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let res = apply_cyclic_voltammetry(ax, &pot, &cur, &cfg, &theme).map_err(core_err)?;
            let peak_to_dict = |pk: Option<CvPeak>| -> PyResult<Option<Py<PyAny>>> {
                pk.map(|p| {
                    py_dict_obj!(py, {
                        "potential" => p.potential, "current" => p.current, "index" => p.index,
                    })
                })
                .transpose()
            };
            py_dict_obj!(py, {
                "anodic_peak" => peak_to_dict(res.anodic_peak)?,
                "cathodic_peak" => peak_to_dict(res.cathodic_peak)?,
                "delta_ep" => res.delta_ep, "e_half" => res.e_half,
                "peak_current_ratio" => res.peak_current_ratio,
                "arrows_emitted" => res.arrows_emitted,
                "convention" => match res.convention {
                    CvConvention::Iupac => "iupac",
                    CvConvention::Us => "us",
                },
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_nyquist(
            &mut self, py: Python<'_>, axes_id: usize,
            z_real: &Bound<'_, PyAny>, z_imag: &Bound<'_, PyAny>,
            frequencies: Option<&Bound<'_, PyAny>>,
        ) -> Py<PyAny>;
        pre {
            let (zr, zi, freqs) = (extract_1d_f64(z_real)?, extract_1d_f64(z_imag)?, opt_1d_f64(frequencies)?);
        }
        cfg NyquistConfig(cycle) [
            negate_imag: bool, @color color, (linewidth, markersize): f64,
            @marker marker, alpha: f32, label: Option<String>,
            annotate_frequencies: bool, max_frequency_labels: usize,
            frequency_decade_tolerance: f64, fit_randles: bool,
            randles_fit_max_z_real: Option<f64>, @color fit_color,
            show_fit_badge: bool, @str unit, label_fontsize: f64, zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let res = apply_nyquist(ax, &zr, &zi, freqs.as_deref(), &cfg, &theme).map_err(core_err)?;
            let randles_fit = res
                .randles_fit
                .map(|rf| -> PyResult<Py<PyAny>> {
                    py_dict_obj!(py, {
                        "r_s" => rf.r_s, "r_ct" => rf.r_ct, "c_dl" => rf.c_dl,
                        "center_x" => rf.center_x, "radius" => rf.radius, "r_squared" => rf.r_squared,
                    })
                })
                .transpose()?;
            py_dict_obj!(py, {
                "frequency_callouts" => py_dict_list!(py, res.frequency_callouts, |c| {
                    "index" => c.index, "frequency_hz" => c.frequency_hz,
                    "z_real" => c.z_real, "neg_z_imag" => c.neg_z_imag, "label" => c.label,
                }),
                "randles_fit" => randles_fit,
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_bode(
            &mut self, py: Python<'_>, axes_id: usize,
            frequencies: &Bound<'_, PyAny>, z_real: &Bound<'_, PyAny>,
            z_imag: &Bound<'_, PyAny>, is_phase: bool,
        ) -> Py<PyAny>;
        pre {
            let (freqs, zr, zi) = (extract_1d_f64(frequencies)?, extract_1d_f64(z_real)?, extract_1d_f64(z_imag)?);
        }
        cfg BodeConfig(cycle) [
            @color color, linewidth: f64, @marker marker, markersize: f64,
            @line linestyle, alpha: f32, label: Option<String>,
            (negate_phase, show_45deg_line, show_grid): bool,
            @str impedance_unit, zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            if is_phase {
                let res = apply_bode_phase(ax, &freqs, &zr, &zi, &cfg, &theme).map_err(core_err)?;
                py_dict_obj!(py, {
                    "frequencies" => res.frequencies, "phase_deg" => res.phase_deg,
                    "peak_phase_deg" => res.peak_phase_deg, "peak_frequency_hz" => res.peak_frequency_hz,
                })
            } else {
                let res = apply_bode_magnitude(ax, &freqs, &zr, &zi, &cfg, &theme).map_err(core_err)?;
                py_dict_obj!(py, {
                    "frequencies" => res.frequencies, "magnitudes" => res.magnitudes,
                    "min_magnitude" => res.min_magnitude, "max_magnitude" => res.max_magnitude,
                })
            }
        }
    }

    sci_cfg_fn! {
        fn sci_add_arrhenius(
            &mut self, py: Python<'_>, axes_id: usize,
            temperatures_k: &Bound<'_, PyAny>, rate_constants: &Bound<'_, PyAny>,
        ) -> Py<PyAny>;
        pre { let (tk, ks) = (extract_1d_f64(temperatures_k)?, extract_1d_f64(rate_constants)?); }
        cfg ArrheniusConfig(cycle) [
            @enum(ArrheniusMode) mode, @color(color, fit_color),
            (marker_size, linewidth): f64, show_confidence_band: bool,
            confidence_level: f64, band_alpha: f32,
            (show_badge, show_top_celsius_axis): bool, @1d_opt top_celsius_ticks,
            (data_label, fit_label): Option<String>, badge_fontsize: f64, zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let res = apply_arrhenius(ax, &tk, &ks, &cfg, &theme).map_err(core_err)?;
            py_dict_obj!(py, {
                "mode" => match res.mode {
                    ArrheniusMode::ArrheniusLn => "arrhenius_ln",
                    ArrheniusMode::ArrheniusLog10 => "arrhenius_log10",
                    ArrheniusMode::Eyring => "eyring",
                },
                "n_points" => res.n_points, "slope" => res.slope, "intercept" => res.intercept,
                "ea_kj_mol" => res.ea_kj_mol, "ea_se_kj_mol" => res.ea_se_kj_mol,
                "pre_exponential" => res.pre_exponential, "delta_h_kj_mol" => res.delta_h_kj_mol,
                "delta_s_j_mol_k" => res.delta_s_j_mol_k, "r_squared" => res.r_squared,
                "top_celsius_ticks" => py_dict_list!(py, res.top_celsius_ticks, |t| {
                    "x_position" => t.x_position, "temp_c" => t.temp_c, "label" => t.label,
                }),
            })
        }
    }

    tie_line_fn!(
        sci_add_tie_line,
        (x_alpha: f64, x_beta: f64, temperature: f64, x0: f64),
        |ax, cfg, theme| apply_tie_line(ax, x_alpha, x_beta, temperature, x0, &cfg, &theme)
    );

    tie_line_fn!(
        sci_add_ternary_tie_line,
        (alpha_comp: (f64, f64, f64), beta_comp: (f64, f64, f64), overall_comp: (f64, f64, f64)),
        |ax, cfg, theme| apply_ternary_tie_line(ax, alpha_comp, beta_comp, overall_comp, &cfg, &theme)
    );

    sci_cfg_fn! {
        fn sci_add_molecule2d(
            &mut self, axes_id: usize,
            atoms: Option<&Bound<'_, PyAny>>, bonds: Option<&Bound<'_, PyAny>>,
            preset: Option<&str>, name: Option<String>, formula: Option<String>,
        ) -> ();
        pre { let mol = parse_molecule2d(atoms, bonds, preset, name, formula)?; }
        cfg Molecule2DConfig(cycle) [
            placement: Option<&Bound<'_, PyAny>> => parse_molecule_placement(placement)?,
            @color bond_color, (bond_width, bond_offset, wedge_half_width): f64,
            dash_count: usize, (label_trim, font_size): f64, @color halo_color, halo_width: f64,
            (show_terminal_carbons, show_all_carbons, cpk_coloring, color_bonds_by_atom, show_title): bool,
            @color(box_facecolor, box_edgecolor), (box_edgewidth, padding, scale): f64,
            offset: (f64, f64), auto_configure_axes: bool, alpha: f32, zorder: Option<i32>,
        ]
        |ax, cfg, theme| { apply_molecule2d(ax, &mol, &cfg, &theme).map_err(core_err) }
    }
}
