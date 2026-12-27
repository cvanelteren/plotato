use super::*;
use crate::chem::test_axes;
use crate::spec::SeriesSpec;

/// Synthesize ideal Randles circuit EIS spectra `(freqs, z_real, z_imag)`.
fn synthetic_randles(
    r_s: f64,
    r_ct: f64,
    c_dl: f64,
    n: usize,
    log_f_start: f64,
    log_f_span: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (mut freqs, mut zr, mut zi) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    for k in 0..n {
        let f = 10.0_f64.powf(log_f_start - log_f_span * (k as f64) / ((n - 1) as f64));
        let w = 2.0 * PI * f;
        let denom = 1.0 + (w * r_ct * c_dl).powi(2);
        freqs.push(f);
        zr.push(r_s + r_ct / denom);
        zi.push(-(w * r_ct * r_ct * c_dl) / denom);
    }
    (freqs, zr, zi)
}

/// Synthesize a realistic single-cycle reversible CV loop with known peak potentials.
fn synthetic_cv(e_pa: f64, e_pc: f64) -> (Vec<f64>, Vec<f64>) {
    let mut e = Vec::new();
    let mut i = Vec::new();
    let n_half = 200usize;
    // Forward oxidative sweep: -0.2 V -> +0.8 V
    for k in 0..=n_half {
        let ek = -0.2 + 1.0 * (k as f64) / (n_half as f64);
        let peak = 2.5 * (-((ek - e_pa) / 0.08).powi(2)).exp();
        let diff = 0.4 / (1.0 + (-12.0 * (ek - e_pa)).exp());
        e.push(ek);
        i.push(peak + diff);
    }
    // Reverse reductive sweep: +0.8 V -> -0.2 V
    for k in 1..=n_half {
        let ek = 0.8 - 1.0 * (k as f64) / (n_half as f64);
        let peak = -2.4 * (-((ek - e_pc) / 0.08).powi(2)).exp();
        let diff = -0.35 / (1.0 + (12.0 * (ek - e_pc)).exp());
        e.push(ek);
        i.push(peak + diff);
    }
    (e, i)
}

#[test]
fn arrhenius_recovers_ea_and_pre_exponential_to_sub_1e6() {
    let true_ea_kj_mol = 64.75_f64;
    let true_a = 3.25e11_f64;
    let temps_k = [280.0, 298.15, 315.0, 333.15, 353.15, 373.15];
    let rates: Vec<f64> = temps_k
        .iter()
        .map(|&t| true_a * (-(true_ea_kj_mol * 1000.0) / (GAS_CONSTANT_R * t)).exp())
        .collect();

    // Natural-log mode
    let mut ax_ln = test_axes();
    let theme = Theme::ultraplot();
    let res_ln = apply_arrhenius(
        &mut ax_ln,
        &temps_k,
        &rates,
        &ArrheniusConfig::default(),
        &theme,
    )
    .expect("apply_arrhenius ln");

    assert!(
        (res_ln.ea_kj_mol - true_ea_kj_mol).abs() < 1e-6,
        "Ea recovery error too large: got {}, expected {}",
        res_ln.ea_kj_mol,
        true_ea_kj_mol
    );
    let rel_a_err = (res_ln.pre_exponential - true_a).abs() / true_a;
    assert!(
        rel_a_err < 1e-6,
        "pre-exponential relative error too large: {rel_a_err}"
    );
    assert!((res_ln.r_squared - 1.0).abs() < 1e-12);
    assert_eq!(res_ln.n_points, temps_k.len());

    // Top-axis Celsius secondary axis emitted & ticks strictly ascending in 1000/T
    assert_eq!(ax_ln.config.secondary_axes.len(), 1);
    assert_eq!(ax_ln.config.secondary_axes[0].side, Side::Top);
    assert!(!res_ln.top_celsius_ticks.is_empty());
    for w in res_ln.top_celsius_ticks.windows(2) {
        assert!(w[0].x_position < w[1].x_position);
        assert!(w[0].temp_c > w[1].temp_c);
    }
    // Verify exact conversion x_position = 1000 / (temp_c + 273.15)
    for t in &res_ln.top_celsius_ticks {
        assert!((t.x_position - 1000.0 / (t.temp_c + KELVIN_OFFSET)).abs() < 1e-12);
    }

    // Confidence band + fit line + scatter emitted
    assert_eq!(ax_ln.series.len(), 3);
    assert!(matches!(ax_ln.series[0], SeriesSpec::FillBetween { .. }));
    assert!(matches!(ax_ln.series[1], SeriesSpec::Line { .. }));
    assert!(matches!(ax_ln.series[2], SeriesSpec::Scatter { .. }));
    assert_eq!(ax_ln.annotations.len(), 1);

    // Log10 mode also recovers Ea < 1e-6
    let mut ax_log10 = test_axes();
    let res_log10 = apply_arrhenius(
        &mut ax_log10,
        &temps_k,
        &rates,
        &ArrheniusConfig {
            mode: ArrheniusMode::ArrheniusLog10,
            ..ArrheniusConfig::default()
        },
        &theme,
    )
    .expect("apply_arrhenius log10");
    assert!((res_log10.ea_kj_mol - true_ea_kj_mol).abs() < 1e-6);
    assert!((res_log10.pre_exponential - true_a).abs() / true_a < 1e-6);

    // Eyring mode recovers exact dH‡ and dS‡
    let true_dh_kj = 52.4_f64;
    let true_ds_j = -48.5_f64;
    let eyring_rates: Vec<f64> = temps_k
        .iter()
        .map(|&t| {
            (BOLTZMANN_KB * t / PLANCK_H)
                * (-(true_dh_kj * 1000.0) / (GAS_CONSTANT_R * t) + true_ds_j / GAS_CONSTANT_R).exp()
        })
        .collect();
    let mut ax_eyring = test_axes();
    let res_ey = apply_arrhenius(
        &mut ax_eyring,
        &temps_k,
        &eyring_rates,
        &ArrheniusConfig {
            mode: ArrheniusMode::Eyring,
            ..ArrheniusConfig::default()
        },
        &theme,
    )
    .expect("apply_arrhenius eyring");
    assert!((res_ey.delta_h_kj_mol.unwrap() - true_dh_kj).abs() < 1e-6);
    assert!((res_ey.delta_s_j_mol_k.unwrap() - true_ds_j).abs() < 1e-6);
}

#[test]
fn cv_detects_peaks_arrows_and_respects_iupac_vs_us_conventions() {
    let (e, i) = synthetic_cv(0.35, 0.25);
    let theme = Theme::ultraplot();

    // IUPAC convention
    let mut ax_iupac = test_axes();
    let res_iupac = apply_cyclic_voltammetry(
        &mut ax_iupac,
        &e,
        &i,
        &CyclicVoltammetryConfig::default(),
        &theme,
    )
    .expect("apply_cyclic_voltammetry iupac");

    assert!(!ax_iupac.config.invert_x);
    assert!(!ax_iupac.config.invert_y);
    assert_eq!(res_iupac.arrows_emitted, 4); // 2 forward + 2 reverse

    let pa = res_iupac.anodic_peak.expect("anodic peak");
    let pc = res_iupac.cathodic_peak.expect("cathodic peak");
    assert!((pa.potential - 0.35).abs() < 0.02, "E_pa={}", pa.potential);
    assert!((pc.potential - 0.25).abs() < 0.02, "E_pc={}", pc.potential);
    assert!(pa.current > 2.0);
    assert!(pc.current < -2.0);

    let dep = res_iupac.delta_ep.expect("delta_ep");
    let e_half = res_iupac.e_half.expect("e_half");
    assert!((dep - (pa.potential - pc.potential).abs()).abs() < 1e-12);
    assert!((e_half - 0.5 * (pa.potential + pc.potential)).abs() < 1e-12);

    // Verify directional arrows are shaftless PatchSpec::Arrow
    let arrow_count = ax_iupac
        .patches
        .iter()
        .filter(|p| matches!(p, PatchSpec::Arrow { linewidth, .. } if *linewidth == 0.0))
        .count();
    assert_eq!(arrow_count, 4);

    // US convention: negative potential right, cathodic current up
    let mut ax_us = test_axes();
    let res_us = apply_cyclic_voltammetry(
        &mut ax_us,
        &e,
        &i,
        &CyclicVoltammetryConfig {
            convention: CvConvention::Us,
            ..CyclicVoltammetryConfig::default()
        },
        &theme,
    )
    .expect("apply_cyclic_voltammetry us");

    assert!(ax_us.config.invert_x);
    assert!(!ax_us.config.invert_y);
    assert_eq!(res_us.convention, CvConvention::Us);
    assert_eq!(res_us.anodic_peak, res_iupac.anodic_peak);
    assert_eq!(res_us.cathodic_peak, res_iupac.cathodic_peak);

    // Verify plotted US trace & peak markers negate IUPAC-signed current so cathodic > 0 upward
    let us_line_y = ax_us.series.iter().find_map(|s| match s {
        SeriesSpec::Line { y, .. } => Some(y),
        _ => None,
    });
    let iupac_line_y = ax_iupac.series.iter().find_map(|s| match s {
        SeriesSpec::Line { y, .. } => Some(y),
        _ => None,
    });
    let (us_y, iupac_y) = (
        us_line_y.expect("us line"),
        iupac_line_y.expect("iupac line"),
    );
    assert_eq!(us_y.len(), iupac_y.len());
    for (&yu, &yi) in us_y.iter().zip(iupac_y.iter()) {
        assert!((yu + yi).abs() < 1e-12);
    }
    let us_peak_ys: Vec<f64> = ax_us
        .series
        .iter()
        .filter_map(|s| match s {
            SeriesSpec::Scatter { y, .. } => y.first().copied(),
            _ => None,
        })
        .collect();
    assert_eq!(us_peak_ys.len(), 2);
    assert!(
        (us_peak_ys[0] + pa.current).abs() < 1e-12,
        "anodic marker should be negated in US mode"
    );
    assert!(
        (us_peak_ys[1] + pc.current).abs() < 1e-12,
        "cathodic marker should be positive in US mode"
    );
    assert!(us_peak_ys[0] < -2.0 && us_peak_ys[1] > 2.0);
}

#[test]
fn nyquist_forces_equal_aspect_annotates_decades_and_fits_randles() {
    let r_s = 12.5_f64;
    let r_ct = 85.0_f64;
    let c_dl = 25e-6_f64; // 25 uF

    // Log-spaced frequencies from 100 kHz down to 0.1 Hz (6 decades, 10 pts/decade)
    let (freqs, zr, zi) = synthetic_randles(r_s, r_ct, c_dl, 61, 5.0, 6.0);

    let mut ax = test_axes();
    let theme = Theme::ultraplot();
    let cfg = NyquistConfig {
        fit_randles: true,
        ..NyquistConfig::default()
    };
    let res = apply_nyquist(&mut ax, &zr, &zi, Some(&freqs), &cfg, &theme).expect("apply_nyquist");

    // Forced equal aspect ratio
    assert_eq!(ax.config.aspect, Some(1.0));

    // Decade frequency callouts placed
    assert!(
        res.frequency_callouts.len() >= 4,
        "expected >= 4 decade callouts, got {}",
        res.frequency_callouts.len()
    );
    let labels: Vec<&str> = res
        .frequency_callouts
        .iter()
        .map(|c| c.label.as_str())
        .collect();
    assert!(labels.contains(&"100 kHz"), "labels={labels:?}");
    assert!(labels.contains(&"1 kHz"), "labels={labels:?}");
    assert!(labels.contains(&"10 Hz"), "labels={labels:?}");
    assert!(labels.contains(&"0.1 Hz"), "labels={labels:?}");

    // Exact Randles semicircle recovery
    let fit = res.randles_fit.expect("randles fit");
    assert!((fit.r_s - r_s).abs() < 1e-6, "r_s={}", fit.r_s);
    assert!((fit.r_ct - r_ct).abs() < 1e-6, "r_ct={}", fit.r_ct);
    assert!(
        (fit.c_dl.unwrap() - c_dl).abs() / c_dl < 1e-6,
        "c_dl={:?}",
        fit.c_dl
    );
    assert!((fit.r_squared - 1.0).abs() < 1e-9);
}

#[test]
fn bode_helpers_configure_scales_and_compute_exact_magnitude_and_phase() {
    let freqs = [1.0, 10.0, 100.0, 1000.0];
    let zr = [100.0, 100.0, 100.0, 100.0];
    let zi = [-100.0, -100.0, -100.0, -100.0]; // -45 deg phase, |Z| = 100 * sqrt(2)
    let theme = Theme::ultraplot();

    let mut ax_mag = test_axes();
    let mag = apply_bode_magnitude(
        &mut ax_mag,
        &freqs,
        &zr,
        &zi,
        &BodeConfig::default(),
        &theme,
    )
    .expect("bode mag");
    assert_eq!(ax_mag.config.xscale, ScaleKind::Log { base: 10.0 });
    assert_eq!(ax_mag.config.yscale, ScaleKind::Log { base: 10.0 });
    assert_eq!(mag.magnitudes.len(), 4);
    assert!((mag.magnitudes[0] - 100.0 * 2.0_f64.sqrt()).abs() < 1e-9);

    let mut ax_phase = test_axes();
    let ph = apply_bode_phase(
        &mut ax_phase,
        &freqs,
        &zr,
        &zi,
        &BodeConfig {
            show_45deg_line: true,
            ..BodeConfig::default()
        },
        &theme,
    )
    .expect("bode phase");
    assert_eq!(ax_phase.config.xscale, ScaleKind::Log { base: 10.0 });
    assert_eq!(ax_phase.config.yscale, ScaleKind::Linear);
    assert!((ph.phase_deg[0] - 45.0).abs() < 1e-9);
    assert_eq!(ax_phase.patches.len(), 1);
}

#[test]
fn student_t_critical_matches_standard_table() {
    // Two-sided 95% CI critical values
    assert!((student_t_critical(0.95, 1) - 12.706_204_7).abs() < 1e-5);
    assert!((student_t_critical(0.95, 5) - 2.570_581_8).abs() < 1e-5);
    assert!((student_t_critical(0.95, 10) - 2.228_138_9).abs() < 1e-5);
    assert!((student_t_critical(0.95, 30) - 2.042_272_5).abs() < 1e-5);
}

#[test]
fn nyquist_randles_fit_handles_warburg_tail() {
    let r_s = 10.0_f64;
    let r_ct = 50.0_f64;
    let c_dl = 20e-6_f64;
    let mut zr = Vec::new();
    let mut zi = Vec::new();
    // Semicircle from high to moderate frequency
    for k in 0..=40 {
        let theta = PI * (1.0 - (k as f64) / 40.0);
        let x = r_s + 0.5 * r_ct + 0.5 * r_ct * theta.cos();
        let y = 0.5 * r_ct * theta.sin();
        zr.push(x);
        zi.push(-y);
    }
    // Add a 45-degree Warburg diffusion tail beyond R_s + R_ct
    for k in 1..=12 {
        let w = (k as f64) * 3.0;
        zr.push(r_s + r_ct + w);
        zi.push(-w);
    }
    let mut ax = test_axes();
    let theme = Theme::ultraplot();
    let res = apply_nyquist(
        &mut ax,
        &zr,
        &zi,
        None,
        &NyquistConfig {
            fit_randles: true,
            ..NyquistConfig::default()
        },
        &theme,
    )
    .expect("nyquist with warburg");
    let fit = res.randles_fit.expect("randles fit");
    assert!((fit.r_s - r_s).abs() < 1e-3, "r_s={}", fit.r_s);
    assert!((fit.r_ct - r_ct).abs() < 1e-3, "r_ct={}", fit.r_ct);
    let _ = c_dl;
}

#[test]
fn handles_nan_inf_empty_and_mismatched_inputs_without_panicking() {
    let theme = Theme::ultraplot();

    // Empty inputs
    let mut ax = test_axes();
    let cv = apply_cyclic_voltammetry(
        &mut ax,
        &[],
        &[],
        &CyclicVoltammetryConfig::default(),
        &theme,
    )
    .expect("empty cv");
    assert!(cv.anodic_peak.is_none());
    let nyq = apply_nyquist(&mut ax, &[], &[], None, &NyquistConfig::default(), &theme)
        .expect("empty nyquist");
    assert!(nyq.randles_fit.is_none());
    assert_eq!(ax.config.aspect, Some(1.0));

    // NaN / Inf inputs
    let mut ax2 = test_axes();
    let nan_arr = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
    apply_cyclic_voltammetry(
        &mut ax2,
        &nan_arr,
        &nan_arr,
        &CyclicVoltammetryConfig::default(),
        &theme,
    )
    .expect("nan cv");
    apply_nyquist(
        &mut ax2,
        &nan_arr,
        &nan_arr,
        Some(&nan_arr),
        &NyquistConfig::default(),
        &theme,
    )
    .expect("nan nyquist");
    apply_bode_magnitude(
        &mut ax2,
        &nan_arr,
        &nan_arr,
        &nan_arr,
        &BodeConfig::default(),
        &theme,
    )
    .expect("nan bode mag");
    apply_bode_phase(
        &mut ax2,
        &nan_arr,
        &nan_arr,
        &nan_arr,
        &BodeConfig::default(),
        &theme,
    )
    .expect("nan bode phase");
    assert!(
        apply_arrhenius(
            &mut ax2,
            &nan_arr,
            &nan_arr,
            &ArrheniusConfig::default(),
            &theme
        )
        .is_err()
    );

    // Length mismatches
    assert!(
        apply_cyclic_voltammetry(
            &mut ax2,
            &[0.0, 1.0],
            &[0.0],
            &CyclicVoltammetryConfig::default(),
            &theme
        )
        .is_err()
    );
    assert!(
        apply_nyquist(
            &mut ax2,
            &[1.0, 2.0],
            &[1.0],
            None,
            &NyquistConfig::default(),
            &theme
        )
        .is_err()
    );
    assert!(
        apply_bode_magnitude(
            &mut ax2,
            &[1.0],
            &[1.0, 2.0],
            &[1.0],
            &BodeConfig::default(),
            &theme
        )
        .is_err()
    );
    assert!(
        apply_arrhenius(
            &mut ax2,
            &[300.0, 310.0],
            &[1.0],
            &ArrheniusConfig::default(),
            &theme
        )
        .is_err()
    );
}

#[test]
fn randles_fit_handles_large_series_resistance_without_cancellation() {
    // R_s = 1e8 Ohm >> R_ct = 10 Ohm previously suffered catastrophic cancellation.
    let (r_s, r_ct, c_dl) = (1.0e8_f64, 10.0_f64, 10e-6_f64);
    let (freqs, zr, zi) = synthetic_randles(r_s, r_ct, c_dl, 41, 5.0, 5.0);
    let neg_zi: Vec<f64> = zi.iter().map(|&v| -v).collect();

    let fit = fit_randles_semicircle(&zr, &neg_zi, Some(&freqs), None)
        .expect("high-Rs Randles fit must succeed");
    assert!(
        (fit.r_s - r_s).abs() < 1e-4,
        "r_s={}, expected={r_s}",
        fit.r_s
    );
    assert!(
        (fit.r_ct - r_ct).abs() < 1e-4,
        "r_ct={}, expected={r_ct}",
        fit.r_ct
    );
    assert!(
        (fit.c_dl.expect("c_dl") - c_dl).abs() / c_dl < 1e-4,
        "c_dl={:?}, expected={c_dl}",
        fit.c_dl
    );
    assert!(fit.r_squared > 0.9999, "r_squared={}", fit.r_squared);
}

#[test]
fn randles_fit_handles_micro_ohm_small_impedance_spectra() {
    // Small-impedance spectrum (R_ct = 1e-8 Ohm) previously failed unscaled cutoffs.
    let (r_s, r_ct, c_dl) = (2.0e-9_f64, 1.0e-8_f64, 5.0e3_f64);
    let (freqs, zr, zi) = synthetic_randles(r_s, r_ct, c_dl, 41, 6.0, 5.0);
    let neg_zi: Vec<f64> = zi.iter().map(|&v| -v).collect();

    let fit = fit_randles_semicircle(&zr, &neg_zi, Some(&freqs), None)
        .expect("micro-ohm Randles fit must succeed");
    assert!(
        (fit.r_s - r_s).abs() / r_ct < 1e-6,
        "r_s={}, expected={r_s}",
        fit.r_s
    );
    assert!(
        (fit.r_ct - r_ct).abs() / r_ct < 1e-6,
        "r_ct={}, expected={r_ct}",
        fit.r_ct
    );
    assert!(
        (fit.c_dl.expect("c_dl") - c_dl).abs() / c_dl < 1e-6,
        "c_dl={:?}, expected={c_dl}",
        fit.c_dl
    );
    assert!((fit.r_squared - 1.0).abs() < 1e-9);
}

#[test]
fn cv_cathodic_positive_keeps_invert_y_false_and_aligns_arrows_and_annotations() {
    let (e, i_iupac) = synthetic_cv(0.35, 0.25);
    let i_cath_pos: Vec<f64> = i_iupac.iter().map(|&v| -v).collect();
    let theme = Theme::ultraplot();

    // IUPAC with cathodic_positive = true: negate plotted y so anodic is positive upward
    let mut ax_iupac = test_axes();
    let res_iupac = apply_cyclic_voltammetry(
        &mut ax_iupac,
        &e,
        &i_cath_pos,
        &CyclicVoltammetryConfig {
            convention: CvConvention::Iupac,
            cathodic_positive: true,
            ..CyclicVoltammetryConfig::default()
        },
        &theme,
    )
    .expect("iupac cathodic_positive");
    assert!(!ax_iupac.config.invert_x);
    assert!(!ax_iupac.config.invert_y);
    let pa = res_iupac.anodic_peak.expect("anodic peak");
    let pc = res_iupac.cathodic_peak.expect("cathodic peak");
    // Raw input sign preserved in CvPeak; plotted markers flipped to IUPAC (+anodic up)
    assert!(pa.current < -2.0);
    assert!(pc.current > 2.0);
    let plotted_scatters: Vec<f64> = ax_iupac
        .series
        .iter()
        .filter_map(|s| match s {
            SeriesSpec::Scatter { y, .. } => y.first().copied(),
            _ => None,
        })
        .collect();
    assert_eq!(plotted_scatters.len(), 2);
    assert!(plotted_scatters[0] > 2.0 && plotted_scatters[1] < -2.0);

    // US with cathodic_positive = true: already cathodic-positive upward, no negation
    let mut ax_us = test_axes();
    let _res_us = apply_cyclic_voltammetry(
        &mut ax_us,
        &e,
        &i_cath_pos,
        &CyclicVoltammetryConfig {
            convention: CvConvention::Us,
            cathodic_positive: true,
            ..CyclicVoltammetryConfig::default()
        },
        &theme,
    )
    .expect("us cathodic_positive");
    assert!(ax_us.config.invert_x);
    assert!(!ax_us.config.invert_y);
    let us_scatters: Vec<f64> = ax_us
        .series
        .iter()
        .filter_map(|s| match s {
            SeriesSpec::Scatter { y, .. } => y.first().copied(),
            _ => None,
        })
        .collect();
    assert_eq!(us_scatters.len(), 2);
    assert!(us_scatters[0] < -2.0 && us_scatters[1] > 2.0);
}

#[test]
fn cv_single_sweep_lsv_does_not_emit_spurious_opposite_peak_or_e_half() {
    // Pure oxidative linear sweep starting at I = 0
    let n = 100usize;
    let e_ox: Vec<f64> = (0..=n)
        .map(|k| -0.2 + 1.0 * (k as f64) / (n as f64))
        .collect();
    let i_ox: Vec<f64> = e_ox
        .iter()
        .map(|&ek| {
            if ek <= -0.15 {
                0.0
            } else {
                2.5 * (-((ek - 0.35) / 0.08).powi(2)).exp()
            }
        })
        .collect();

    let mut ax_ox = test_axes();
    let theme = Theme::ultraplot();
    let res_ox = apply_cyclic_voltammetry(
        &mut ax_ox,
        &e_ox,
        &i_ox,
        &CyclicVoltammetryConfig::default(),
        &theme,
    )
    .expect("oxidative LSV");

    assert!(res_ox.anodic_peak.is_some());
    assert!(
        res_ox.cathodic_peak.is_none(),
        "oxidative LSV must not invent a cathodic peak"
    );
    assert!(res_ox.delta_ep.is_none());
    assert!(res_ox.e_half.is_none());
    assert!(res_ox.peak_current_ratio.is_none());
    assert!(
        !ax_ox
            .patches
            .iter()
            .any(|p| matches!(p, PatchSpec::VLine { .. })),
        "oxidative LSV must not emit an E_1/2 guide line"
    );
    assert!(
        !ax_ox
            .annotations
            .iter()
            .any(|a| a.text.contains("E_{\\mathrm{pc}}")),
        "oxidative LSV must not annotate E_pc"
    );

    // Pure reductive linear sweep starting at I = 0
    let e_red: Vec<f64> = e_ox.iter().copied().rev().collect();
    let i_red: Vec<f64> = i_ox.iter().copied().rev().map(|v| -v).collect();
    let mut ax_red = test_axes();
    let res_red = apply_cyclic_voltammetry(
        &mut ax_red,
        &e_red,
        &i_red,
        &CyclicVoltammetryConfig::default(),
        &theme,
    )
    .expect("reductive LSV");
    assert!(res_red.anodic_peak.is_none());
    assert!(res_red.cathodic_peak.is_some());
    assert!(res_red.delta_ep.is_none());
    assert!(res_red.e_half.is_none());
}

#[test]
fn nyquist_resets_log_scales_keeps_summit_headroom_and_places_badge_top_left() {
    let (r_s, r_ct, c_dl) = (10.0_f64, 80.0_f64, 20e-6_f64);
    let (mut freqs, mut zr, mut zi) = synthetic_randles(r_s, r_ct, c_dl, 61, 5.0, 6.0);
    // Append a 45-degree Warburg tail in upper right
    for k in 1..=10 {
        let w = (k as f64) * 3.5;
        freqs.push(0.1 / (1.0 + k as f64));
        zr.push(r_s + r_ct + w);
        zi.push(-w);
    }

    let mut ax = test_axes();
    ax.config.xscale = ScaleKind::Log { base: 10.0 };
    ax.config.yscale = ScaleKind::Log { base: 10.0 };
    let theme = Theme::ultraplot();
    let _res = apply_nyquist(
        &mut ax,
        &zr,
        &zi,
        Some(&freqs),
        &NyquistConfig {
            fit_randles: true,
            show_fit_badge: true,
            ..NyquistConfig::default()
        },
        &theme,
    )
    .expect("nyquist on reused log axes");

    // Log scales reset to Linear
    assert_eq!(ax.config.xscale, ScaleKind::Linear);
    assert_eq!(ax.config.yscale, ScaleKind::Linear);
    assert_eq!(ax.config.aspect, Some(1.0));

    // Fit badge placed at top-left (clear of upper-right Warburg tail)
    let badge = ax
        .annotations
        .iter()
        .find(|a| a.in_axes_fraction && a.text.contains("R_{\\mathrm{ct}}"))
        .expect("fit badge");
    assert!((badge.x - 0.04).abs() < 1e-12);
    assert!((badge.y - 0.95).abs() < 1e-12);
    assert_eq!(badge.align, TextAlign::Left);

    // Summit frequency callout sits well inside auto top margin
    let y_max = zi.iter().map(|&v| -v).fold(0.0_f64, f64::max);
    let y_min = zi.iter().map(|&v| -v).fold(f64::INFINITY, f64::min);
    let y_span = y_max - y_min;
    let auto_top = y_max + ax.config.margin_y.unwrap_or(0.05) * y_span;
    let max_callout_y = ax
        .annotations
        .iter()
        .filter(|a| !a.in_axes_fraction)
        .map(|a| a.y)
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        max_callout_y + 0.10 * y_span <= auto_top + 1e-9,
        "callout y={max_callout_y} should have headroom below auto_top={auto_top}"
    );
}

#[test]
fn arrhenius_resets_log_scales_formats_overflow_a_and_sub_1k_celsius_ticks() {
    // 1. Non-finite format_sci_mathtext never silently returns "0"
    assert_eq!(format_sci_mathtext(f64::NAN), "\\mathrm{NaN}");
    assert_eq!(format_sci_mathtext(f64::INFINITY), "\\infty");
    assert_eq!(format_sci_mathtext(f64::NEG_INFINITY), "-\\infty");
    assert_eq!(
        format_sci_from_log10(800.0 / LN_10, false),
        "2.73 \\times 10^{347}"
    );

    // 2. Arrhenius with intercept = 800.0 (exp(800) overflows f64) on previously-log axes
    let temps_k = [298.35, 298.50, 298.65, 298.80]; // sub-1 K span (25.20 C .. 25.65 C)
    let slope = -230.0_f64;
    let intercept = 800.0_f64;
    let rates: Vec<f64> = temps_k
        .iter()
        .map(|&t| (intercept + slope * (1000.0 / t)).exp())
        .collect();

    let mut ax = test_axes();
    ax.config.xscale = ScaleKind::Log { base: 10.0 };
    ax.config.yscale = ScaleKind::Log { base: 10.0 };
    let theme = Theme::ultraplot();
    let res = apply_arrhenius(
        &mut ax,
        &temps_k,
        &rates,
        &ArrheniusConfig::default(),
        &theme,
    )
    .expect("arrhenius overflow A + sub-1K");

    // Log scales reset to Linear
    assert_eq!(ax.config.xscale, ScaleKind::Linear);
    assert_eq!(ax.config.yscale, ScaleKind::Linear);

    // Overflowing pre-exponential badge prints exact 2.73 \times 10^{347}, never "$A = 0$"
    let badge = ax.annotations.first().expect("arrhenius badge");
    assert!(
        !badge.text.contains("$A = 0$"),
        "badge must not print $A = 0$: {}",
        badge.text
    );
    assert!(
        badge.text.contains("$A = 2.73 \\times 10^{347}$"),
        "unexpected badge text: {}",
        badge.text
    );

    // Sub-1 K top Celsius ticks: >= 2 ticks strictly inside [t_k_min, t_k_max]
    let t_min = 298.35_f64;
    let t_max = 298.80_f64;
    assert!(
        res.top_celsius_ticks.len() >= 2,
        "expected >= 2 sub-1 K ticks, got {:?}",
        res.top_celsius_ticks
    );
    for tick in &res.top_celsius_ticks {
        let tk = tick.temp_c + KELVIN_OFFSET;
        assert!(
            tk >= t_min && tk <= t_max,
            "tick {} C ({tk} K) outside [{t_min}, {t_max}]",
            tick.temp_c
        );
        assert!(
            tick.label.contains('.'),
            "expected decimal Celsius label on sub-1 K span, got {:?}",
            tick.label
        );
    }

    // Ultra-narrow sub-0.01 K fallback also stays strictly inside [t_k_min, t_k_max]
    let narrow = compute_arrhenius_celsius_ticks(298.30, 298.305, None);
    assert!(narrow.len() >= 2, "narrow ticks={narrow:?}");
    for tick in &narrow {
        let tk = tick.temp_c + KELVIN_OFFSET;
        assert!(
            (298.30..=298.305).contains(&tk),
            "narrow tick {tk} K outside [298.30, 298.305]"
        );
    }
}
