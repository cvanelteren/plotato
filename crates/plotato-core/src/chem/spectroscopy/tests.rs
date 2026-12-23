use super::*;
use crate::chem::test_axes;
use crate::spec::SeriesSpec;

fn lorentzian(x: f64, center: f64, height: f64, gamma: f64) -> f64 {
    let u = (x - center) / gamma;
    height / (1.0 + u * u)
}

#[test]
fn pick_peaks_finds_prominent_peaks_respects_distance_and_handles_descending_x() {
    // Synthetic 3-peak spectrum with a tiny noise bump and a closely spaced shoulder
    let n = 401;
    let x: Vec<f64> = (0..n).map(|i| 10.0 - (i as f64) * 0.025).collect(); // descending ppm
    let y: Vec<f64> = x
        .iter()
        .map(|&v| {
            lorentzian(v, 7.25, 1.0, 0.08)
                + lorentzian(v, 3.65, 0.75, 0.08)
                + lorentzian(v, 3.50, 0.35, 0.05) // close shoulder within 0.15
                + lorentzian(v, 1.25, 0.90, 0.08)
                + lorentzian(v, 5.00, 0.03, 0.04) // below prominence
        })
        .collect();

    let peaks = pick_peaks(&x, &y, 0.15, 0.4, 5);
    assert_eq!(peaks.len(), 3, "expected 3 main peaks, got {peaks:?}");
    let peak_xs: Vec<f64> = peaks.iter().map(|&i| x[i]).collect();
    // Returned sorted by ascending x
    assert!((peak_xs[0] - 1.25).abs() < 0.05);
    assert!((peak_xs[1] - 3.65).abs() < 0.05);
    assert!((peak_xs[2] - 7.25).abs() < 0.05);

    // Edge cases: NaN/Inf/empty/mismatched never panic, and NaN gaps are never bridged
    assert!(pick_peaks(&[], &[], 0.1, 0.1, 5).is_empty());
    assert!(pick_peaks(&[0.0, 1.0], &[1.0], 0.1, 0.1, 5).is_empty());
    let nan_x = [0.0, 1.0, f64::NAN, 2.0, 3.0, 4.0];
    let nan_y = [0.0, 1.0, f64::INFINITY, 5.0, 1.0, 0.0];
    // Index 3 sits directly on a NaN gap boundary so it must NOT form a spurious peak.
    assert!(pick_peaks(&nan_x, &nan_y, 0.5, 0.1, 5).is_empty());
    // True interior peaks inside contiguous finite runs on either side of a NaN gap ARE found.
    let nan_x2 = [0.0, 1.0, 2.0, f64::NAN, 3.0, 4.0, 5.0];
    let nan_y2 = [0.0, 3.0, 0.0, f64::INFINITY, 0.0, 5.0, 0.0];
    assert_eq!(pick_peaks(&nan_x2, &nan_y2, 0.5, 0.1, 5), vec![1, 5]);
}

#[test]
fn deconflict_label_positions_preserves_monotonicity_and_min_sep() {
    // Dense cluster of colliding peaks plus an isolated peak
    let xs = [1.20, 1.22, 1.25, 1.26, 1.28, 4.50, 7.25, 7.27];
    let min_sep = 0.25;
    let out = deconflict_label_positions(&xs, min_sep);

    assert_eq!(out.len(), xs.len());
    for w in out.windows(2) {
        assert!(
            w[1] - w[0] >= min_sep - 1e-9,
            "monotonicity or min_sep violated: {} -> {} (diff = {})",
            w[0],
            w[1],
            w[1] - w[0]
        );
    }
    // Isolated peak at 4.50 should remain unshifted
    assert!((out[5] - 4.50).abs() < 1e-6);

    // Descending input preserves descending order with >= min_sep gap
    let desc = [7.30, 7.28, 7.25, 1.20];
    let out_desc = deconflict_label_positions(&desc, 0.20);
    for w in out_desc.windows(2) {
        assert!(w[0] - w[1] >= 0.20 - 1e-9);
    }

    // Degenerate / NaN inputs are safe
    assert!(deconflict_label_positions(&[], 0.2).is_empty());
    let with_nan = deconflict_label_positions(&[1.0, f64::NAN, 1.05], 0.5);
    assert!(with_nan[1].is_nan());
    assert!((with_nan[2] - with_nan[0]) >= 0.5 - 1e-9);
}

#[test]
fn ms_cosine_similarity_is_one_on_identical_and_zero_on_disjoint() {
    let mz = [77.04, 105.03, 122.04, 149.02, 180.06];
    let inten = [35.0, 100.0, 48.0, 22.0, 65.0];

    let (score_same, matches_same) = ms_cosine_similarity(&mz, &inten, &mz, &inten, 0.01);
    assert!(
        (score_same - 1.0).abs() < 1e-12,
        "identical spectra must have cosine = 1.0, got {score_same}"
    );
    assert_eq!(matches_same.len(), mz.len());

    // Scale invariance: multiplying reference intensities by 7.5 still yields 1.0
    let scaled: Vec<f64> = inten.iter().map(|v| v * 7.5).collect();
    let (score_scaled, _) = ms_cosine_similarity(&mz, &inten, &mz, &scaled, 0.01);
    assert!((score_scaled - 1.0).abs() < 1e-12);

    // Disjoint spectra yield 0.0
    let other_mz = [55.0, 91.0, 200.0];
    let other_int = [50.0, 80.0, 40.0];
    let (score_disjoint, matches_disjoint) =
        ms_cosine_similarity(&mz, &inten, &other_mz, &other_int, 0.02);
    assert_eq!(score_disjoint, 0.0);
    assert!(matches_disjoint.is_empty());
}

#[test]
fn apply_nmr_spectrum_inverts_x_emits_integrals_and_multiplet_tree() {
    let mut ax = test_axes();
    let theme = Theme::ultraplot();

    // Synthetic ethanol-like 1H NMR: triplet ~1.25 ppm (3H), quartet ~3.70 ppm (2H), singlet ~2.60 ppm (1H)
    let n = 801;
    let ppm: Vec<f64> = (0..n).map(|i| (i as f64) * 0.01).collect(); // 0..8 ppm
    let intensity: Vec<f64> = ppm
        .iter()
        .map(|&d| {
            // Triplet centered at 1.25 (J = 7 Hz at 400 MHz => 0.0175 ppm)
            lorentzian(d, 1.2325, 0.45, 0.012)
                + lorentzian(d, 1.25, 0.90, 0.012)
                + lorentzian(d, 1.2675, 0.45, 0.012)
                // Singlet at 2.60
                + lorentzian(d, 2.60, 0.55, 0.015)
                // Quartet at 3.70
                + lorentzian(d, 3.67375, 0.25, 0.012)
                + lorentzian(d, 3.69125, 0.75, 0.012)
                + lorentzian(d, 3.70875, 0.75, 0.012)
                + lorentzian(d, 3.72625, 0.25, 0.012)
        })
        .collect();

    let cfg = NmrSpectrumConfig {
        integrals: vec![
            NmrIntegralRegion::new(1.05, 1.45),
            NmrIntegralRegion::new(2.45, 2.75),
            NmrIntegralRegion::new(3.50, 3.90),
        ],
        multiplets: vec![
            NmrMultipletTree::new(3.70, vec![7.0, 7.0, 7.0], 400.0).with_label("q, J = 7.0 Hz"),
        ],
        ..NmrSpectrumConfig::default()
    };

    let res =
        apply_nmr_spectrum(&mut ax, &ppm, &intensity, &cfg, &theme).expect("apply_nmr_spectrum");

    assert!(ax.config.invert_x, "NMR x-axis must be inverted");
    assert_eq!(
        ax.config.xlabel.as_deref(),
        Some("Chemical shift ($\\delta$, ppm)")
    );
    assert!(!res.peak_indices.is_empty());
    assert_eq!(res.integrals.len(), 3);
    // Normalized smallest integral is 1.0
    let min_norm = res
        .integrals
        .iter()
        .map(|t| t.3)
        .fold(f64::INFINITY, f64::min);
    assert!((min_norm - 1.0).abs() < 1e-6);

    // Spectrum line + peak leader line + integral curve + multiplet tree = 4 Line series
    assert_eq!(ax.series.len(), 4);
    assert!(!ax.annotations.is_empty());
    assert!(!ax.patches.is_empty()); // baseline HLine

    // Length mismatch returns Err
    assert!(apply_nmr_spectrum(&mut ax, &[1.0, 2.0], &[1.0], &cfg, &theme).is_err());
}

#[test]
fn apply_ir_spectrum_supports_transmittance_and_absorbance_modes() {
    let theme = Theme::ultraplot();
    let n = 361;
    let wn: Vec<f64> = (0..n).map(|i| 400.0 + (i as f64) * 10.0).collect(); // 400..4000 cm^-1
    // Transmittance spectrum (%T): strong O-H at 3350, C=O at 1720, fingerprint at 1050
    let trans: Vec<f64> = wn
        .iter()
        .map(|&v| {
            96.0 - lorentzian(v, 3350.0, 55.0, 90.0)
                - lorentzian(v, 1720.0, 72.0, 28.0)
                - lorentzian(v, 1050.0, 48.0, 35.0)
        })
        .collect();

    let mut ax_t = test_axes();
    let res_t = apply_ir_spectrum(&mut ax_t, &wn, &trans, &IrSpectrumConfig::default(), &theme)
        .expect("apply_ir_spectrum transmittance");

    assert!(ax_t.config.invert_x, "IR x-axis must be inverted");
    assert_eq!(
        ax_t.config.xlabel.as_deref(),
        Some("Wavenumber ($\\tilde{\\nu}$, cm$^{-1}$)")
    );
    assert_eq!(
        ax_t.config.ylabel.as_deref(),
        Some("Transmittance ($T$, %)")
    );
    assert_eq!(res_t.peak_indices.len(), 3);
    let picked_wn: Vec<f64> = res_t.peak_indices.iter().map(|&i| wn[i]).collect();
    assert!((picked_wn[0] - 1050.0).abs() <= 20.0);
    assert!((picked_wn[1] - 1720.0).abs() <= 20.0);
    assert!((picked_wn[2] - 3350.0).abs() <= 20.0);
    // Functional-group VSpan patches emitted (O-H, C-H, C=O, Fingerprint)
    let vspans = ax_t
        .patches
        .iter()
        .filter(|p| matches!(p, PatchSpec::VSpan { .. }))
        .count();
    assert_eq!(vspans, 4);

    // Absorbance mode
    let abs_y: Vec<f64> = trans
        .iter()
        .map(|&t| (100.0 / t.max(1.0)).log10())
        .collect();
    let mut ax_a = test_axes();
    let cfg_a = IrSpectrumConfig {
        mode: IrMode::Absorbance,
        ..IrSpectrumConfig::default()
    };
    let res_a = apply_ir_spectrum(&mut ax_a, &wn, &abs_y, &cfg_a, &theme)
        .expect("apply_ir_spectrum absorbance");
    assert_eq!(ax_a.config.ylabel.as_deref(), Some("Absorbance ($A$)"));
    assert_eq!(res_a.peak_indices.len(), 3);
}

#[test]
fn apply_ms_mirror_emits_butterfly_sticks_cosine_badge_and_neutral_loss_arrow() {
    let mut ax = test_axes();
    let theme = Theme::ultraplot();

    let q_mz = [77.04, 105.03, 122.04, 140.05, 180.06];
    let q_int = [35.0, 100.0, 48.0, 15.0, 65.0];
    let r_mz = [77.04, 105.035, 122.04, 162.05, 180.06];
    let r_int = [38.0, 95.0, 50.0, 20.0, 62.0];

    let cfg = MsMirrorConfig {
        mz_tolerance: 0.02,
        neutral_losses: vec![MsNeutralLoss::new(180.06, 122.04).with_label("-C2H2O2 (58.02 Da)")],
        ..MsMirrorConfig::default()
    };

    let res = apply_ms_mirror(&mut ax, &q_mz, &q_int, &r_mz, &r_int, &cfg, &theme)
        .expect("apply_ms_mirror");

    assert_eq!(res.n_query_peaks, 5);
    assert_eq!(res.n_ref_peaks, 5);
    assert_eq!(res.matched_peaks.len(), 4);
    assert!(res.cosine_similarity > 0.95 && res.cosine_similarity < 1.0);

    // Verify query sticks go UP (+y) and reference sticks go DOWN (-y)
    let mut has_pos = false;
    let mut has_neg = false;
    for s in &ax.series {
        if let SeriesSpec::Line { y, .. } = s {
            if y.iter().any(|&v| v.is_finite() && v > 50.0) {
                has_pos = true;
            }
            if y.iter().any(|&v| v.is_finite() && v < -50.0) {
                has_neg = true;
            }
        }
    }
    assert!(
        has_pos && has_neg,
        "mirror plot must have both + and - sticks"
    );

    // Cosine badge present in axes fraction coordinates
    assert!(
        ax.annotations
            .iter()
            .any(|a| a.in_axes_fraction && a.text.contains("Cosine =")),
        "cosine similarity badge must be emitted"
    );
    // Zero baseline HLine and neutral-loss Arrow patch emitted
    assert!(
        ax.patches
            .iter()
            .any(|p| matches!(p, PatchSpec::HLine { y, .. } if *y == 0.0))
    );
    assert!(
        ax.patches
            .iter()
            .any(|p| matches!(p, PatchSpec::Arrow { .. }))
    );
}

#[test]
fn graceful_handling_of_empty_nan_inf_and_flat_plateau_inputs() {
    let theme = Theme::ultraplot();

    // Flat-top plateau peak is resolved at its midpoint
    let x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let y = [0.0, 1.0, 5.0, 5.0, 5.0, 0.0];
    let plateau_peaks = pick_peaks(&x, &y, 1.0, 0.1, 3);
    assert_eq!(plateau_peaks, vec![3]);

    // Empty and all-NaN spectra never panic and return clean Ok results
    let mut ax_nmr = test_axes();
    let res_nmr = apply_nmr_spectrum(
        &mut ax_nmr,
        &[f64::NAN, f64::INFINITY],
        &[1.0, f64::NEG_INFINITY],
        &NmrSpectrumConfig::default(),
        &theme,
    )
    .expect("nan nmr");
    assert!(ax_nmr.config.invert_x);
    assert!(res_nmr.peak_indices.is_empty());

    let mut ax_ir = test_axes();
    let res_ir = apply_ir_spectrum(&mut ax_ir, &[], &[], &IrSpectrumConfig::default(), &theme)
        .expect("empty ir");
    assert!(ax_ir.config.invert_x);
    assert!(res_ir.peak_indices.is_empty());

    let mut ax_ms = test_axes();
    let res_ms = apply_ms_mirror(
        &mut ax_ms,
        &[f64::NAN, 100.0],
        &[10.0, -5.0],
        &[],
        &[],
        &MsMirrorConfig::default(),
        &theme,
    )
    .expect("degenerate ms");
    assert_eq!(res_ms.cosine_similarity, 0.0);
    assert_eq!(res_ms.n_query_peaks, 0);
    assert_eq!(res_ms.n_ref_peaks, 0);

    assert_eq!(IrMode::from_name("%T").unwrap(), IrMode::Transmittance);
    assert_eq!(IrMode::from_name("absorbance").unwrap(), IrMode::Absorbance);
    assert!(IrMode::from_name("unknown").is_err());
}

#[test]
fn ms_cosine_similarity_handles_extreme_intensity_scaling_without_overflow_or_underflow() {
    let mz = [77.04, 105.03, 122.04, 180.06];
    let huge = [3.5e200, 1.0e201, 4.8e200, 6.5e200];
    let tiny = [3.5e-200, 1.0e-199, 4.8e-200, 6.5e-200];
    let ultra_huge = [1.0e305, 5.0e304, 2.0e305, 8.0e304];
    let ultra_tiny = [1.0e-305, 5.0e-306, 2.0e-305, 8.0e-306];

    let (score_huge, m_huge) = ms_cosine_similarity(&mz, &huge, &mz, &huge, 0.01);
    assert!(
        (score_huge - 1.0).abs() < 1e-12,
        "huge identical spectra must yield cosine = 1.0, got {score_huge}"
    );
    assert_eq!(m_huge.len(), mz.len());

    let (score_tiny, m_tiny) = ms_cosine_similarity(&mz, &tiny, &mz, &tiny, 0.01);
    assert!(
        (score_tiny - 1.0).abs() < 1e-12,
        "tiny identical spectra must yield cosine = 1.0, got {score_tiny}"
    );
    assert_eq!(m_tiny.len(), mz.len());

    let (score_cross, m_cross) = ms_cosine_similarity(&mz, &huge, &mz, &tiny, 0.01);
    assert!(
        (score_cross - 1.0).abs() < 1e-12,
        "cross-scale identical spectra must yield cosine = 1.0, got {score_cross}"
    );
    assert_eq!(m_cross.len(), mz.len());

    let (score_ultra, m_ultra) = ms_cosine_similarity(&mz, &ultra_huge, &mz, &ultra_tiny, 0.01);
    assert!((score_ultra - 1.0).abs() < 1e-12);
    assert_eq!(m_ultra.len(), mz.len());
}

#[test]
fn match_ms_peaks_and_cosine_solve_exact_bipartite_matching() {
    // Classic greedy-failure counterexample: greedy picks (100.025, 100.01) and drops the rest.
    let q_mz = [100.00, 100.025];
    let q_int = [90.0, 100.0];
    let r_mz = [100.01, 100.03];
    let r_int = [100.0, 80.0];

    let (score, matches) = ms_cosine_similarity(&q_mz, &q_int, &r_mz, &r_int, 0.02);
    assert_eq!(
        matches.len(),
        2,
        "optimal 1-to-1 matching must pair both peaks"
    );
    assert_eq!(matches[0].query_idx, 0);
    assert_eq!(matches[0].ref_idx, 0);
    assert_eq!(matches[1].query_idx, 1);
    assert_eq!(matches[1].ref_idx, 1);

    let expected = (90.0 * 100.0 + 100.0 * 80.0)
        / ((90.0_f64.powi(2) + 100.0_f64.powi(2)).sqrt()
            * (100.0_f64.powi(2) + 80.0_f64.powi(2)).sqrt());
    assert!(
        (score - expected).abs() < 1e-12 && score > 0.98,
        "expected optimal cosine {expected}, got {score}"
    );

    // Asymmetric component (3 query x 2 ref -> transposed Hungarian path).
    let q3_mz = [200.00, 200.02, 200.04];
    let q3_int = [85.0, 100.0, 90.0];
    let r2_mz = [200.01, 200.03];
    let r2_int = [100.0, 95.0];
    let m32 = match_ms_peaks(&q3_mz, &q3_int, &r2_mz, &r2_int, 0.015);
    // Best 2 pairs: (q1=100, r0=100) + (q2=90, r1=95) => 10000 + 8550 = 18550
    // vs (q0=85, r0=100) + (q1=100, r1=95) => 8500 + 9500 = 18000.
    assert_eq!(m32.len(), 2);
    let weight_sum: f64 = m32
        .iter()
        .map(|m| q3_int[m.query_idx] * r2_int[m.ref_idx])
        .sum();
    assert!(
        (weight_sum - 18_550.0).abs() < 1e-9,
        "got weight sum {weight_sum}"
    );
}

#[test]
fn nmr_multiplet_tree_clears_peak_labels_without_overlap() {
    let mut ax = test_axes();
    let theme = Theme::ultraplot();

    let n = 801;
    let ppm: Vec<f64> = (0..n).map(|i| (i as f64) * 0.01).collect();
    let intensity: Vec<f64> = ppm
        .iter()
        .map(|&d| {
            lorentzian(d, 3.67375, 0.25, 0.012)
                + lorentzian(d, 3.69125, 0.75, 0.012)
                + lorentzian(d, 3.70875, 0.75, 0.012)
                + lorentzian(d, 3.72625, 0.25, 0.012)
        })
        .collect();

    let cfg = NmrSpectrumConfig {
        auto_pick_peaks: true,
        multiplets: vec![
            NmrMultipletTree::new(3.70, vec![7.0, 7.0, 7.0], 400.0).with_label("q, J = 7.0 Hz"),
        ],
        ..NmrSpectrumConfig::default()
    };

    let res =
        apply_nmr_spectrum(&mut ax, &ppm, &intensity, &cfg, &theme).expect("apply_nmr_spectrum");
    assert!(!res.peak_indices.is_empty());

    // Find highest peak label annotation near 3.70 ppm (numeric peak labels).
    let peak_label_max_y = ax
        .annotations
        .iter()
        .filter(|a| a.text != "q, J = 7.0 Hz")
        .map(|a| a.y)
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(peak_label_max_y.is_finite());

    // Last series is the multiplet tree; find its lowest finite y (bottom of leaf drops).
    let tree_min_y = match ax.series.last() {
        Some(SeriesSpec::Line { y, .. }) => y
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f64::INFINITY, f64::min),
        other => panic!("expected multiplet tree Line series, got {other:?}"),
    };

    let y_span = intensity.iter().copied().fold(0.0_f64, f64::max);
    let expected_label_top = peak_label_max_y + 0.075 * y_span;
    assert!(
        tree_min_y > expected_label_top,
        "multiplet leaf bottom ({tree_min_y}) must clear peak label top ({expected_label_top})"
    );

    let (_, ylim_top) = ax.config.ylim.expect("auto ylim");
    let mp_lbl = ax
        .annotations
        .iter()
        .find(|a| a.text == "q, J = 7.0 Hz")
        .expect("multiplet label");
    assert!(ylim_top > mp_lbl.y + 0.05 * y_span);
}

#[test]
fn ms_mirror_neutral_loss_arrows_and_cosine_badge_clear_peak_labels() {
    let mut ax = test_axes();
    let theme = Theme::ultraplot();

    // Place base peak (100%) on the right half so both neutral-loss and cosine badge clearance are exercised.
    let q_mz = [77.04, 122.04, 180.06];
    let q_int = [35.0, 55.0, 100.0];
    let r_mz = [77.04, 122.04, 180.06];
    let r_int = [40.0, 50.0, 100.0];

    let cfg = MsMirrorConfig {
        neutral_losses: vec![MsNeutralLoss::new(180.06, 122.04).with_label("-58.02 Da")],
        ..MsMirrorConfig::default()
    };

    apply_ms_mirror(&mut ax, &q_mz, &q_int, &r_mz, &r_int, &cfg, &theme).expect("apply_ms_mirror");

    let base_peak_lbl = ax
        .annotations
        .iter()
        .find(|a| !a.in_axes_fraction && a.text == "180.06" && a.y > 0.0)
        .expect("query base peak label");
    let label_h = 10.5;
    let base_peak_top = base_peak_lbl.y + label_h;

    let nl_arrow_y = ax
        .patches
        .iter()
        .find_map(|p| match p {
            PatchSpec::Arrow { y, .. } => Some(*y),
            _ => None,
        })
        .expect("neutral loss arrow");
    assert!(
        nl_arrow_y > base_peak_top + 4.0,
        "neutral-loss arrow ({nl_arrow_y}) must sit cleanly above base-peak label top ({base_peak_top})"
    );

    let (ylim_lo, ylim_hi) = ax.config.ylim.expect("auto ylim");
    let nl_lbl = ax
        .annotations
        .iter()
        .find(|a| a.text == "-58.02 Da")
        .expect("neutral-loss label");
    let nl_top_frac = ((nl_lbl.y + label_h) - ylim_lo) / (ylim_hi - ylim_lo);
    let base_top_frac = (base_peak_top - ylim_lo) / (ylim_hi - ylim_lo);
    assert!(
        base_top_frac < 0.85 && nl_top_frac <= 0.85,
        "right-side peak ({base_top_frac:.3}) and neutral-loss ({nl_top_frac:.3}) must clear cosine badge"
    );
}

#[test]
fn pick_peaks_handles_prominence_overflow_descending_dupx_and_large_n() {
    // Huge opposite-sign finite extremes overflow `peak - saddle` to +inf; must not be dropped.
    let x_ext = [0.0, 1.0, 2.0];
    let y_ext = [-1.0e308, 1.0e308, -1.0e308];
    assert_eq!(pick_peaks(&x_ext, &y_ext, 1.0, 0.1, 3), vec![1]);

    // Descending trace with duplicate x that is monotonically decreasing must produce ZERO fake peaks.
    let x_desc_mono = [4.0, 3.0, 3.0, 2.0];
    let y_desc_mono = [5.0, 4.0, 1.0, 0.0];
    assert!(pick_peaks(&x_desc_mono, &y_desc_mono, 0.1, 0.0, 5).is_empty());

    // Descending trace with a genuine peak at a duplicate x preserves exact prominence.
    let x_desc_peak = [4.0, 3.0, 3.0, 2.0];
    let y_desc_peak = [4.0, 5.0, 1.0, 0.0];
    assert_eq!(pick_peaks(&x_desc_peak, &y_desc_peak, 0.5, 0.0, 5), vec![1]);
    // True prominence is 5.0 - 4.0 = 1.0, NOT 4.0 (which the old reversed sort produced).
    assert!(pick_peaks(&x_desc_peak, &y_desc_peak, 2.0, 0.0, 5).is_empty());

    // Verify O(N) monotonic-stack prominence bounds match brute-force O(N^2) on noisy spectrum.
    let m = 256;
    let run: Vec<usize> = (0..m).collect();
    let noisy_y: Vec<f64> = (0..m)
        .map(|i| {
            let t = i as f64;
            ((t * 0.37).sin() * 2.0 + (t * 1.13).cos()).round() * 0.5
        })
        .collect();
    let (lmin, rmin) = compute_run_prominence_bounds(&run, &noisy_y);
    for mid in 0..m {
        let py = noisy_y[mid];
        let mut brute_l = py;
        let mut i = mid;
        while i > 0 {
            i -= 1;
            brute_l = brute_l.min(noisy_y[i]);
            if noisy_y[i] > py {
                break;
            }
        }
        let mut brute_r = py;
        let mut j = mid + 1;
        while j < m {
            brute_r = brute_r.min(noisy_y[j]);
            if noisy_y[j] > py {
                break;
            }
            j += 1;
        }
        assert!((lmin[mid] - brute_l).abs() < 1e-12);
        assert!((rmin[mid] - brute_r).abs() < 1e-12);
    }

    // Large-N O(N) scalability test: 50,000 samples with 5 embedded peaks.
    let big_n = 50_000usize;
    let big_x: Vec<f64> = (0..big_n).map(|i| i as f64).collect();
    let mut big_y: Vec<f64> = (0..big_n).map(|i| ((i % 7) as f64) * 0.01).collect();
    for &pos in &[5_000usize, 15_000, 25_000, 35_000, 45_000] {
        big_y[pos] = 10.0;
    }
    let found = pick_peaks(&big_x, &big_y, 5.0, 500.0, 10);
    assert_eq!(found, vec![5_000, 15_000, 25_000, 35_000, 45_000]);
}

#[test]
fn pick_peaks_prominence_nms_prefers_sharp_peak_over_broad_hump_ripple() {
    // Broad hump summit at x=0.5 (h=1.15, prom=1.15) with a tiny flank ripple at x=4.0
    // (h=1.02, prom=0.02) next to a sharp prominent peak at x=6.0 (h=0.95, prom=0.95).
    let x = [0.0, 0.5, 3.0, 4.0, 4.5, 5.0, 6.0, 7.0];
    let y = [0.0, 1.15, 1.00, 1.02, 1.00, 0.0, 0.95, 0.0];

    // Within min_distance_x = 3.0, ripple (x=4.0) and sharp peak (x=6.0) compete.
    let by_prom = pick_peaks(&x, &y, 0.01, 3.0, 2);
    assert_eq!(
        by_prom,
        vec![1, 6],
        "prominence-descending NMS must keep sharp peak over tiny flank ripple"
    );

    let by_height = pick_peaks_with_priority(&x, &y, 0.01, 3.0, 2, PeakPriority::Height);
    assert_eq!(by_height, vec![1, 3]);
}

#[test]
fn bounded_deconfliction_2d_ms_labels_and_ir_band_labels_prevent_collisions() {
    // 1. Bounded PAV keeps edge cluster strictly within [0.0, 10.0] while honoring min_sep.
    let edge_xs = [0.05, 0.10, 0.15, 0.20];
    let bounded = deconflict_label_positions_bounded(&edge_xs, 0.5, 0.0, 10.0);
    for &v in &bounded {
        assert!((0.0..=10.0).contains(&v), "out of bounds: {v}");
    }
    for w in bounded.windows(2) {
        assert!(w[1] - w[0] >= 0.5 - 1e-9, "min_sep violated: {bounded:?}");
    }

    // 2. Font-aware spacing scales up with font size.
    let small_sep = estimate_label_min_sep(10.0, 7.0, 5);
    let large_sep = estimate_label_min_sep(10.0, 14.0, 5);
    assert!(large_sep > small_sep * 1.5);

    // 3. 2D MS label deconfliction keeps base peak unshifted and avoids tall stick collision.
    let mut ax_ms = test_axes();
    let theme = Theme::ultraplot();
    let q_mz = [100.0, 102.0, 200.0];
    let q_int = [100.0, 20.0, 50.0];
    apply_ms_mirror(
        &mut ax_ms,
        &q_mz,
        &q_int,
        &q_mz,
        &q_int,
        &MsMirrorConfig::default(),
        &theme,
    )
    .expect("apply_ms_mirror");
    let lbl_100 = ax_ms
        .annotations
        .iter()
        .find(|a| !a.in_axes_fraction && a.text == "100.00" && a.y > 0.0)
        .expect("base peak 100.00");
    let lbl_102 = ax_ms
        .annotations
        .iter()
        .find(|a| !a.in_axes_fraction && a.text == "102.00" && a.y > 0.0)
        .expect("nearby low peak 102.00");
    assert!(
        (lbl_100.x - 100.0).abs() < 1e-9,
        "base peak must stay anchored over its stick, got {}",
        lbl_100.x
    );
    // Low peak label at y ~ 25 must clear the tall stick at x = 100.0 (not overlap it).
    let box_w = estimate_label_min_sep(100.0, 7.5, 6);
    let clears_stick = lbl_102.y >= 101.0 || (lbl_102.x - 0.5 * box_w) >= 100.0;
    assert!(
        clears_stick,
        "low peak label at ({}, {}) collides with tall stick at x=100",
        lbl_102.x, lbl_102.y
    );

    // 4. IR adjacent narrow functional-group band labels are deconflicted inside [xmin, xmax].
    let mut ax_ir = test_axes();
    let wn: Vec<f64> = (0..361).map(|i| 400.0 + (i as f64) * 10.0).collect();
    let trans: Vec<f64> = wn.iter().map(|_| 95.0).collect();
    let cfg_ir = IrSpectrumConfig {
        auto_pick_peaks: false,
        functional_groups: Some(vec![
            IrBandRegion::new(1650.0, 1700.0, "Amide I", None),
            IrBandRegion::new(1700.0, 1750.0, "Ester", None),
            IrBandRegion::new(1750.0, 1800.0, "Anhydride", None),
        ]),
        ..IrSpectrumConfig::default()
    };
    apply_ir_spectrum(&mut ax_ir, &wn, &trans, &cfg_ir, &theme).expect("apply_ir_spectrum");
    let mut band_xs: Vec<f64> = ax_ir.annotations.iter().map(|a| a.x).collect();
    band_xs.sort_by(|a, b| a.total_cmp(b));
    assert_eq!(band_xs.len(), 3);
    for &bx in &band_xs {
        assert!((400.0..=4000.0).contains(&bx));
    }
    for w in band_xs.windows(2) {
        assert!(
            w[1] - w[0] > 150.0,
            "adjacent IR band labels must be separated, got {band_xs:?}"
        );
    }
}

#[test]
fn ms_duplicate_mz_aggregation_centroiding_and_two_pointer_scaling() {
    // Exact-duplicate m/z entries aggregate intensities and keep valid in-bounds original indices.
    let q_mz = [100.0, 100.0, 200.0];
    let q_int = [40.0, 60.0, 50.0];
    let r_mz = [100.0, 200.0];
    let r_int = [100.0, 50.0];

    let (score, matches) = ms_cosine_similarity(&q_mz, &q_int, &r_mz, &r_int, 0.01);
    assert!(
        (score - 1.0).abs() < 1e-12,
        "aggregated duplicate m/z must yield cosine = 1.0, got {score}"
    );
    assert_eq!(matches.len(), 2);
    assert_eq!(matches[0].query_idx, 1); // strongest duplicate at index 1 (60.0 > 40.0)
    assert_eq!(matches[0].ref_idx, 0);
    assert_eq!(matches[1].query_idx, 2);
    assert_eq!(matches[1].ref_idx, 1);

    // Near-duplicate centroiding helper merges within tolerance with weighted mean m/z.
    let (cmz, cint) = centroid_ms_peaks(
        &[100.00, 100.01, 200.00],
        &[1.0e200, 3.0e200, 2.0e200],
        0.02,
    );
    assert_eq!(cmz.len(), 2);
    assert!((cmz[0] - 100.0075).abs() < 1e-12);
    assert!((cint[0] - 4.0e200).abs() / 4.0e200 < 1e-12);
    assert!((cmz[1] - 200.0).abs() < 1e-12);

    // Two-pointer tolerance scan scales cleanly to large spectra (5,000 x 5,000).
    let n = 5_000usize;
    let big_q_mz: Vec<f64> = (0..n).map(|i| 50.0 + (i as f64) * 0.25).collect();
    let big_q_int: Vec<f64> = (0..n).map(|i| 10.0 + ((i % 97) as f64)).collect();
    let big_r_mz: Vec<f64> = (0..n).map(|i| 50.005 + (i as f64) * 0.25).collect();
    let (big_score, big_matches) =
        ms_cosine_similarity(&big_q_mz, &big_q_int, &big_r_mz, &big_q_int, 0.02);
    assert_eq!(big_matches.len(), n);
    assert!((big_score - 1.0).abs() < 1e-12);
}
