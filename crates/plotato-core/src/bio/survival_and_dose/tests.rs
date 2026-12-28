use super::hill_fit::{eval_4pl_log10, run_lm_4pl};
use super::kaplan_meier::{chi2_survival, ln_gamma, quadratic_form_pinv, solve_linear_system};
use super::*;
use crate::scale::ScaleKind;
use crate::spec::GridCell;
use crate::spec::{AxesSpec, SeriesSpec, StepMode};
use crate::stat_plots::norm_ppf;
use plotato_style::{LineStyle, MarkerShape, Theme};
use std::f64::consts::PI;

fn fresh_axes() -> AxesSpec {
    AxesSpec::new(
        0,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    )
}

#[test]
fn special_functions_match_exact_identities() {
    // ln_gamma(0.5) = ln(sqrt(pi)), ln_gamma(5) = ln(24).
    assert!((ln_gamma(0.5) - 0.5 * PI.ln()).abs() < 1e-13);
    assert!((ln_gamma(1.0)).abs() < 1e-13);
    assert!((ln_gamma(5.0) - 24.0_f64.ln()).abs() < 1e-13);

    // Q(1, x) = exp(-x) exactly for chi^2 with df = 2.
    for &x in &[0.2, 1.5, 4.0, 12.0] {
        assert!((chi2_survival(2.0 * x, 2) - (-x).exp()).abs() < 1e-12);
    }
    // Q(2, x) = (1 + x) * exp(-x) for chi^2 with df = 4.
    assert!((chi2_survival(6.0, 4) - 4.0 * (-3.0_f64).exp()).abs() < 1e-12);
    // Critical value chi^2_{1, 0.95} = 3.84145882 -> p = 0.05.
    assert!((chi2_survival(3.841_458_820_694_124, 1) - 0.05).abs() < 1e-7);
}

#[test]
fn kaplan_meier_matches_hand_calculated_values_with_censoring() {
    // Hand calculation:
    // Observations: (2, E), (3, C), (5, E), (5, E), (7, C), (9, E)
    // n=6 initially:
    // t=0: S=1.0
    // t=2: n=6, d=1 -> S = 5/6, G = 1/(6*5) = 1/30
    // t=3: n=5, d=0, c=1 -> S = 5/6 (censored at (3, 5/6)), n -> 4
    // t=5: n=4, d=2 -> S = (5/6)*(2/4) = 5/12, G = 1/30 + 2/(4*2) = 1/30 + 1/4 = 17/60
    // t=7: n=2, d=0, c=1 -> S = 5/12 (censored at (7, 5/12)), n -> 1
    // t=9: n=1, d=1 -> S = 0.0
    // Median survival: first t with S(t) <= 0.5 is t = 5.0.
    let times = [5.0, 2.0, 9.0, 3.0, 7.0, 5.0];
    let events = [true, true, true, false, false, true];

    let km = kaplan_meier_estimate(&times, &events, 0.05).expect("valid KM estimate");
    assert_eq!(km.times, vec![0.0, 2.0, 3.0, 5.0, 7.0, 9.0]);

    let expected_s = [1.0, 5.0 / 6.0, 5.0 / 6.0, 5.0 / 12.0, 5.0 / 12.0, 0.0];
    for (got, exp) in km.survival.iter().zip(expected_s.iter()) {
        assert!((got - exp).abs() < 1e-12, "got {got}, expected {exp}");
    }

    // Verify Greenwood log-log 95% CI at t = 5.0 (index 3):
    let s5: f64 = 5.0 / 12.0;
    let g5: f64 = 1.0 / 30.0 + 1.0 / 4.0;
    let z = norm_ppf(0.975);
    let se_ll = g5.sqrt() / s5.ln().abs();
    let expected_lo5 = s5.powf((z * se_ll).exp());
    let expected_hi5 = s5.powf((-z * se_ll).exp());
    assert!((km.ci_low[3] - expected_lo5).abs() < 1e-10);
    assert!((km.ci_high[3] - expected_hi5).abs() < 1e-10);

    // Verify CI monotonicity and [0, 1] containment bounds everywhere, with terminal S(t) = 0
    // carrying forward the last defined ci_high rather than collapsing to [0.0, 0.0].
    for i in 0..km.times.len() {
        assert!(km.ci_low[i] >= 0.0 && km.ci_low[i] <= km.survival[i] + 1e-12);
        assert!(km.ci_high[i] >= km.survival[i] - 1e-12 && km.ci_high[i] <= 1.0);
        if km.survival[i] <= 0.0 {
            assert_eq!(km.ci_low[i], 0.0);
            assert!((km.ci_high[i] - expected_hi5).abs() < 1e-10);
        }
    }

    // Verify censored markers and median survival.
    assert_eq!(km.censored_times, vec![3.0, 7.0]);
    assert!((km.censored_survival[0] - 5.0 / 6.0).abs() < 1e-12);
    assert!((km.censored_survival[1] - 5.0 / 12.0).abs() < 1e-12);
    assert_eq!(km.median_survival, Some(5.0));
}

#[test]
fn log_rank_test_separates_distinct_hazards_and_matches_exact_2group() {
    // Hand-verified 2-group case:
    // Group A: events at 1, 2, 3, 4; Group B: events at 5, 6, 7, 8
    // Exact chi^2 = 7.3444068..., p = 0.006727... < 0.01
    let t_a = [1.0, 2.0, 3.0, 4.0];
    let e_a = [true, true, true, true];
    let t_b = [5.0, 6.0, 7.0, 8.0];
    let e_b = [true, true, true, true];

    let (chi2, pval) =
        log_rank_test(&[(&t_a, &e_a), (&t_b, &e_b)]).expect("log-rank should succeed");
    assert!((chi2 - 7.344_406_8).abs() < 1e-4, "chi2 = {chi2}");
    assert!(pval < 0.01, "expected p < 0.01, got {pval}");

    // Identical cohorts should yield chi^2 = 0 and p = 1.
    let (chi2_eq, pval_eq) =
        log_rank_test(&[(&t_a, &e_a), (&t_a, &e_a)]).expect("identical groups valid");
    assert!(chi2_eq.abs() < 1e-12);
    assert!((pval_eq - 1.0).abs() < 1e-12);

    // 3-group separated hazards should also have p < 0.01.
    let t_c = [10.0, 11.0, 12.0, 13.0];
    let e_c = [true, true, true, true];
    let (chi2_3, pval_3) =
        log_rank_test(&[(&t_a, &e_a), (&t_b, &e_b), (&t_c, &e_c)]).expect("3-group log-rank");
    assert!(chi2_3 > 10.0, "3-group chi2 = {chi2_3}");
    assert!(pval_3 < 0.01, "3-group pval = {pval_3}");
}

#[test]
fn number_at_risk_counts_exact_thresholds() {
    let times = [1.0, 2.5, 5.0, 5.0, 8.0, f64::NAN, 12.0];
    let eval = [0.0, 2.5, 5.0, 6.0, 12.0, 15.0];
    assert_eq!(number_at_risk(&times, &eval), vec![6, 5, 4, 2, 1, 0]);
}

#[test]
fn fit_4pl_hill_recovers_known_parameters_within_1_percent() {
    let true_bottom = 8.0;
    let true_top = 96.0;
    let true_ic50 = 2.5e-6;
    let true_slope = 1.65;

    // 9 log-spaced concentrations with 3 replicates each and deterministic small noise.
    let log_doses = [-9.0, -8.25, -7.5, -6.75, -6.0, -5.25, -4.5, -3.75, -3.0];
    let noise_offsets = [-0.35, 0.0, 0.35];
    let mut doses = Vec::new();
    let mut responses = Vec::new();
    for &u in &log_doses {
        let d = 10.0_f64.powf(u);
        let clean =
            true_bottom + (true_top - true_bottom) / (1.0 + (d / true_ic50).powf(true_slope));
        for &eps in &noise_offsets {
            doses.push(d);
            responses.push(clean + eps);
        }
    }

    let fit = fit_4pl_hill(&doses, &responses).expect("inhibitory 4PL fit");
    assert!(
        ((fit.bottom - true_bottom) / true_bottom).abs() < 0.01,
        "bottom: got {}, true {}",
        fit.bottom,
        true_bottom
    );
    assert!(
        ((fit.top - true_top) / true_top).abs() < 0.01,
        "top: got {}, true {}",
        fit.top,
        true_top
    );
    assert!(
        ((fit.ic50 - true_ic50) / true_ic50).abs() < 0.01,
        "ic50: got {}, true {}",
        fit.ic50,
        true_ic50
    );
    assert!(
        ((fit.hill_slope - true_slope) / true_slope).abs() < 0.01,
        "slope: got {}, true {}",
        fit.hill_slope,
        true_slope
    );
    assert!(fit.r_squared > 0.999);

    // Also verify a stimulatory / agonist curve (negative hill_slope, bottom < top).
    let ag_bottom = 12.0;
    let ag_top = 120.0;
    let ag_ec50 = 15.0;
    let ag_slope = -1.4;
    let ag_doses: Vec<f64> = (-2..=5).map(|k| 10.0_f64.powf(k as f64 * 0.5)).collect();
    let ag_resps: Vec<f64> = ag_doses
        .iter()
        .map(|&d| ag_bottom + (ag_top - ag_bottom) / (1.0 + (d / ag_ec50).powf(ag_slope)))
        .collect();
    let ag_fit = fit_4pl_hill(&ag_doses, &ag_resps).expect("agonist 4PL fit");
    assert!(((ag_fit.bottom - ag_bottom) / ag_bottom).abs() < 0.01);
    assert!(((ag_fit.top - ag_top) / ag_top).abs() < 0.01);
    assert!(((ag_fit.ic50 - ag_ec50) / ag_ec50).abs() < 0.01);
    assert!(((ag_fit.hill_slope - ag_slope) / ag_slope).abs() < 0.01);
    assert!(ag_fit.r_squared > 0.9999);
}

#[test]
fn apply_kaplan_meier_and_risk_table_emit_valid_specs() {
    let theme = Theme::ultraplot();
    let mut ax = fresh_axes();
    let groups = vec![
        KmGroupInput::new(
            "Control",
            vec![2.0, 4.0, 5.0, 6.0, 8.0],
            vec![true, true, false, true, true],
        ),
        KmGroupInput::new(
            "Treatment",
            vec![6.0, 9.0, 12.0, 14.0, 16.0],
            vec![true, false, true, true, false],
        ),
    ];
    let summary = apply_kaplan_meier(&mut ax, &groups, &KmConfig::default(), &theme)
        .expect("apply_kaplan_meier");

    assert_eq!(summary.curves.len(), 2);
    assert_eq!(summary.group_colors.len(), 2);
    assert!(summary.log_rank_pvalue.is_some());
    assert!(ax.series.iter().any(|s| matches!(
        s,
        SeriesSpec::Line {
            step: StepMode::Post,
            ..
        }
    )));
    assert!(
        ax.series
            .iter()
            .any(|s| matches!(s, SeriesSpec::FillBetween { .. }))
    );
    assert!(ax.series.iter().any(|s| matches!(
        s,
        SeriesSpec::Scatter {
            marker: MarkerShape::Plus,
            ..
        }
    )));
    assert_eq!(ax.annotations.len(), 1);
    assert_eq!(ax.config.xlabel.as_deref(), Some("Time ($t$)"));
    assert_eq!(
        ax.config.ylabel.as_deref(),
        Some("Survival probability ($S(t)$)")
    );

    let eval_times = [0.0, 4.0, 8.0, 12.0, 16.0];
    let names: Vec<String> = groups.iter().map(|g| g.label.clone()).collect();
    let counts: Vec<Vec<usize>> = groups
        .iter()
        .map(|g| number_at_risk(&g.times, &eval_times))
        .collect();
    let mut risk_ax = fresh_axes();
    apply_risk_table(
        &mut risk_ax,
        &names,
        &eval_times,
        &counts,
        &summary.group_colors,
        &theme,
    );
    assert_eq!(risk_ax.annotations.len(), names.len() * eval_times.len());
    assert_eq!(
        risk_ax.config.yticklabels,
        Some(vec!["Treatment".to_string(), "Control".to_string()])
    );
}

#[test]
fn apply_dose_response_emits_log10_axis_and_primitives() {
    let theme = Theme::ultraplot();
    let mut ax = fresh_axes();
    let doses: Vec<f64> = vec![1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e-2, 1.0, 100.0];
    let responses: Vec<f64> = doses
        .iter()
        .map(|&d| 5.0 + 95.0 / (1.0 + (d / 0.5).powf(1.3)))
        .collect();
    let curves = vec![DoseCurveInput::new("Compound A", doses, responses)];
    let cfg = DoseResponseConfig {
        dose_unit: Some("nM".to_string()),
        ..DoseResponseConfig::default()
    };

    let fits = apply_dose_response(&mut ax, &curves, &cfg, &theme).expect("dose response");
    assert_eq!(fits.len(), 1);
    assert!((fits[0].ic50 - 0.5).abs() < 0.01);
    assert_eq!(ax.config.xscale, ScaleKind::Log { base: 10.0 });
    assert_eq!(ax.config.xlabel.as_deref(), Some("Concentration ($c$, nM)"));
    assert!(
        ax.series
            .iter()
            .any(|s| matches!(s, SeriesSpec::Scatter { .. }))
    );
    assert!(
        ax.series
            .iter()
            .any(|s| matches!(s, SeriesSpec::ErrorBar { .. }))
    );
    assert!(ax.series.iter().any(|s| matches!(
        s,
        SeriesSpec::Line {
            linestyle: LineStyle::Dashed,
            ..
        }
    )));
    assert_eq!(ax.annotations.len(), 1);
    // Verify standing convention: no circular/middle dots in badge or labels.
    for ann in &ax.annotations {
        assert!(!ann.text.contains('·') && !ann.text.contains('•') && !ann.text.contains('●'));
    }
}

#[test]
fn invalid_and_degenerate_inputs_fail_gracefully_without_panics() {
    assert!(kaplan_meier_estimate(&[], &[], 0.05).is_err());
    assert!(kaplan_meier_estimate(&[1.0], &[true, false], 0.05).is_err());
    assert!(kaplan_meier_estimate(&[-1.0, 2.0], &[true, true], 0.05).is_err());
    assert!(kaplan_meier_estimate(&[1.0], &[true], 0.0).is_err());
    assert!(kaplan_meier_estimate(&[f64::NAN], &[true], 0.05).is_err());

    // All censored: valid curve with median_survival == None.
    let km_cens =
        kaplan_meier_estimate(&[1.0, 3.0, 5.0], &[false, false, false], 0.05).expect("cens");
    assert_eq!(km_cens.median_survival, None);
    assert_eq!(km_cens.censored_times, vec![1.0, 3.0, 5.0]);

    assert!(log_rank_test(&[]).is_none());
    assert!(log_rank_test(&[(&[1.0, 2.0], &[true, true])]).is_none());
    assert!(log_rank_test(&[(&[1.0], &[false]), (&[2.0], &[false])]).is_none());

    assert!(fit_4pl_hill(&[1.0, 2.0], &[10.0, 5.0]).is_err());
    assert!(fit_4pl_hill(&[1.0, 1.0, 1.0, 1.0], &[1.0, 2.0, 3.0, 4.0]).is_err());
    assert!(fit_4pl_hill(&[-1.0, 0.0, f64::NAN, 1.0], &[1.0, 2.0, 3.0, 4.0]).is_err());
    // Fewer than 4 distinct concentrations must fail even with >= 4 total points.
    assert!(
        fit_4pl_hill(&[1.0, 1.0, 10.0, 10.0], &[90.0, 88.0, 12.0, 10.0]).is_err(),
        "2 distinct concentrations must be rejected"
    );
    assert!(
        fit_4pl_hill(
            &[1.0, 1.0, 10.0, 10.0, 100.0, 100.0],
            &[95.0, 93.0, 50.0, 48.0, 10.0, 8.0]
        )
        .is_err(),
        "3 distinct concentrations must be rejected"
    );
}

#[test]
fn log_rank_test_rank_deficient_is_permutation_invariant() {
    // 3-group test where one group is empty or all-censored before the first event.
    // All 6 permutations must match the 2-group Mantel-Cox statistic and p-value (df = 1).
    let t_a = [1.0, 2.0, 3.0, 4.0, 6.0];
    let e_a = [true, true, true, false, true];
    let t_b = [3.0, 5.0, 7.0, 8.0, 9.0, 11.0, 12.0];
    let e_b = [true, true, true, false, true, true, true];

    let (ref_chi2, ref_p) =
        log_rank_test(&[(&t_a, &e_a), (&t_b, &e_b)]).expect("2-group reference");

    let empty_t: [f64; 0] = [];
    let empty_e: [bool; 0] = [];
    let pre_cens_t = [0.1, 0.2, 0.5];
    let pre_cens_e = [false, false, false];

    let perms3 = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];

    for &(label, g2_t, g2_e) in &[
        ("empty", &empty_t[..], &empty_e[..]),
        ("pre_censored", &pre_cens_t[..], &pre_cens_e[..]),
    ] {
        let base: [(&[f64], &[bool]); 3] = [(&t_a, &e_a), (&t_b, &e_b), (g2_t, g2_e)];
        for perm in perms3 {
            let ordered = [base[perm[0]], base[perm[1]], base[perm[2]]];
            let (chi2, pval) =
                log_rank_test(&ordered).unwrap_or_else(|| panic!("{label} perm {perm:?} failed"));
            assert!(
                (chi2 - ref_chi2).abs() < 1e-10,
                "{label} perm {perm:?}: chi2 {chi2} != ref {ref_chi2}"
            );
            assert!(
                (pval - ref_p).abs() < 1e-10,
                "{label} perm {perm:?}: pval {pval} != ref {ref_p}"
            );
        }
    }

    // 4-group test with 3 active groups of unequal sizes (3, 5, 7) and 1 pre-censored group:
    // tests all 24 permutations for exact rank = 2 and permutation invariance.
    let t_c = [8.0, 10.0, 13.0];
    let e_c = [true, true, true];
    let (ref3_chi2, ref3_p) =
        log_rank_test(&[(&t_a, &e_a), (&t_b, &e_b), (&t_c, &e_c)]).expect("3-group reference");

    let base4: [(&[f64], &[bool]); 4] = [
        (&t_a, &e_a),
        (&t_b, &e_b),
        (&t_c, &e_c),
        (&pre_cens_t, &pre_cens_e),
    ];
    let mut perm_count = 0usize;
    for i in 0..4 {
        for j in 0..4 {
            if j == i {
                continue;
            }
            for k in 0..4 {
                if k == i || k == j {
                    continue;
                }
                let l = 6 - i - j - k;
                perm_count += 1;
                let ordered = [base4[i], base4[j], base4[k], base4[l]];
                let (chi2, pval) = log_rank_test(&ordered).expect("4-group rank-2");
                assert!(
                    (chi2 - ref3_chi2).abs() < 1e-10,
                    "4-group perm [{i},{j},{k},{l}]: chi2 {chi2} != ref {ref3_chi2}"
                );
                assert!(
                    (pval - ref3_p).abs() < 1e-10,
                    "4-group perm [{i},{j},{k},{l}]: pval {pval} != ref {ref3_p}"
                );
            }
        }
    }
    assert_eq!(perm_count, 24);

    // Verify matrix-norm-relative pivot threshold in solve_linear_system.
    let near_singular = vec![vec![10.0, 10.0], vec![10.0, 10.0 + 1e-12]];
    assert!(solve_linear_system(near_singular, vec![1.0, 1.0]).is_none());
    let tiny_well_cond = vec![vec![2e-20, 0.0], vec![0.0, 4e-20]];
    let sol = solve_linear_system(tiny_well_cond, vec![6e-20, 12e-20])
        .expect("well-conditioned tiny matrix");
    assert!((sol[0] - 3.0).abs() < 1e-12);
    assert!((sol[1] - 3.0).abs() < 1e-12);

    // Verify scale invariance and zero-matrix handling in quadratic_form_pinv.
    assert!(quadratic_form_pinv(&[vec![0.0, 0.0], vec![0.0, 0.0]], &[1.0, -1.0]).is_none());
    let v_unit = vec![vec![2.0, -2.0], vec![-2.0, 2.0]];
    let u_unit = vec![1.0, -1.0];
    let (c_unit, r_unit) = quadratic_form_pinv(&v_unit, &u_unit).expect("unit pinv");
    let scale = 1e-18;
    let v_tiny: Vec<Vec<f64>> = v_unit
        .iter()
        .map(|row| row.iter().map(|&x| x * scale).collect())
        .collect();
    let u_tiny: Vec<f64> = u_unit.iter().map(|&x| x * scale.sqrt()).collect();
    let (c_tiny, r_tiny) = quadratic_form_pinv(&v_tiny, &u_tiny).expect("tiny pinv");
    assert_eq!(r_unit, 1);
    assert_eq!(r_tiny, 1);
    assert!((c_unit - c_tiny).abs() < 1e-12);
}

#[test]
fn kaplan_meier_terminal_zero_survival_ci_carries_forward_upper_bound_without_pinch() {
    let times = [2.0, 4.0, 6.0, 8.0];
    let events = [true, true, true, true];
    let km = kaplan_meier_estimate(&times, &events, 0.05).expect("terminal S=0 KM");

    let n = km.times.len();
    assert_eq!(km.survival[n - 1], 0.0);
    assert_eq!(km.ci_low[n - 1], 0.0);
    assert!(
        (km.ci_high[n - 1] - km.ci_high[n - 2]).abs() < 1e-15 && km.ci_high[n - 1] > 0.5,
        "terminal S=0 should carry forward last defined ci_high (> 0), got {}",
        km.ci_high[n - 1]
    );
    for i in 0..n {
        assert!(km.ci_low[i].is_finite() && km.ci_high[i].is_finite());
        assert!(0.0 <= km.ci_low[i] && km.ci_low[i] <= km.survival[i] + 1e-12);
        assert!(km.survival[i] - 1e-12 <= km.ci_high[i] && km.ci_high[i] <= 1.0);
    }

    let theme = Theme::ultraplot();
    let mut ax = fresh_axes();
    let groups = vec![KmGroupInput::new(
        "AllEvents",
        times.to_vec(),
        events.to_vec(),
    )];
    apply_kaplan_meier(&mut ax, &groups, &KmConfig::default(), &theme)
        .expect("apply_kaplan_meier with terminal S=0");
    ax.validate().expect("AxesSpec must validate cleanly");

    let mut saw_band = false;
    for series in &ax.series {
        if let SeriesSpec::FillBetween { x, y1, y2, .. } = series {
            saw_band = true;
            assert!(x.len() >= 2);
            assert!(x.iter().all(|v| v.is_finite()), "NaN in band x");
            assert!(y1.iter().all(|v| v.is_finite()), "NaN in band y1");
            assert!(y2.iter().all(|v| v.is_finite()), "NaN in band y2");
            assert_eq!(*x.last().unwrap(), 8.0);
            // Band must not pinch to [0.0, 0.0] at t_max.
            assert!((*y2.last().unwrap() - km.ci_high[n - 2]).abs() < 1e-15);
            assert!(*y2.last().unwrap() > 0.5);
        }
    }
    assert!(saw_band, "expected a FillBetween CI band");

    // All subjects failing at a single time > 0 also emits a finite non-zero band [0, 1].
    let km_jump = kaplan_meier_estimate(&[5.0, 5.0], &[true, true], 0.05).expect("single jump");
    assert_eq!(*km_jump.ci_low.last().unwrap(), 0.0);
    assert_eq!(*km_jump.ci_high.last().unwrap(), 1.0);
    let mut ax_jump = fresh_axes();
    let jump_groups = vec![KmGroupInput::new(
        "SingleJump",
        vec![5.0, 5.0],
        vec![true, true],
    )];
    apply_kaplan_meier(&mut ax_jump, &jump_groups, &KmConfig::default(), &theme)
        .expect("apply_kaplan_meier single jump");
    ax_jump.validate().expect("single jump validates");
    for series in &ax_jump.series {
        if let SeriesSpec::FillBetween { x, y1, y2, .. } = series {
            assert!(x.iter().all(|v| v.is_finite()));
            assert!(y1.iter().all(|v| v.is_finite()));
            assert!(y2.iter().all(|v| v.is_finite()));
            assert_eq!(*y2.last().unwrap(), 1.0);
        }
    }
}

#[test]
fn kaplan_meier_tiny_alpha_ci_avoids_cancellation() {
    // Construct a 200-subject cohort so Greenwood SE is modest at S(t) = 0.5.
    let times: Vec<f64> = (1..=200).map(|i| i as f64).collect();
    let events: Vec<bool> = (1..=200).map(|i| i <= 120).collect();

    // alpha_ci = 1e-17 causes 1.0 - 0.5 * alpha_ci == 1.0 in f64; lower-tail
    // -norm_ppf(0.5 * alpha_ci) avoids cancellation and gives z ≈ 8.573944.
    let z_tiny = -norm_ppf(0.5 * 1e-17);
    assert!(
        z_tiny.is_finite() && (z_tiny - 8.573_944).abs() < 1e-4,
        "z_tiny = {z_tiny}"
    );

    let km_95 = kaplan_meier_estimate(&times, &events, 0.05).expect("alpha=0.05");
    let km_12 = kaplan_meier_estimate(&times, &events, 1e-12).expect("alpha=1e-12");
    let km_17 = kaplan_meier_estimate(&times, &events, 1e-17).expect("alpha=1e-17");

    // Index 100 corresponds to t = 100 where S(t) = 0.5.
    assert!((km_17.survival[100] - 0.5).abs() < 1e-12);
    assert!(
        km_17.ci_low[100] > 0.0 && km_17.ci_low[100] < 0.5,
        "tiny alpha ci_low should be strictly in (0, 0.5), got {}",
        km_17.ci_low[100]
    );
    assert!(
        km_17.ci_high[100] > 0.5 && km_17.ci_high[100] < 1.0,
        "tiny alpha ci_high should be strictly in (0.5, 1), got {}",
        km_17.ci_high[100]
    );
    // Strictly wider intervals as alpha_ci decreases.
    assert!(km_17.ci_low[100] < km_12.ci_low[100] && km_12.ci_low[100] < km_95.ci_low[100]);
    assert!(km_17.ci_high[100] > km_12.ci_high[100] && km_12.ci_high[100] > km_95.ci_high[100]);
}

#[test]
fn fit_4pl_hill_handles_small_large_and_near_flat_scales() {
    let log_doses = [-9.0, -8.25, -7.5, -6.75, -6.0, -5.25, -4.5, -3.75, -3.0];
    let doses: Vec<f64> = log_doses.iter().map(|&u| 10.0_f64.powf(u)).collect();
    let true_ic50 = 2.5e-6;
    let true_slope = 1.65;

    // 1. Tiny response magnitude (y_span ~ 8.8e-10).
    let scale_small = 1e-11;
    let b_small = 8.0 * scale_small;
    let t_small = 96.0 * scale_small;
    let y_small: Vec<f64> = doses
        .iter()
        .map(|&d| b_small + (t_small - b_small) / (1.0 + (d / true_ic50).powf(true_slope)))
        .collect();
    let fit_small = fit_4pl_hill(&doses, &y_small).expect("small-scale 4PL fit");
    assert!(((fit_small.bottom - b_small) / b_small).abs() < 1e-3);
    assert!(((fit_small.top - t_small) / t_small).abs() < 1e-3);
    assert!(((fit_small.ic50 - true_ic50) / true_ic50).abs() < 1e-3);
    assert!(((fit_small.hill_slope - true_slope) / true_slope).abs() < 1e-3);
    assert!(fit_small.r_squared > 0.9999);

    // 2. Huge response magnitude with large offset (y ~ 1e9 + 1e8).
    let offset_big = 1e9;
    let scale_big = 1e6;
    let b_big = offset_big + 8.0 * scale_big;
    let t_big = offset_big + 96.0 * scale_big;
    let y_big: Vec<f64> = doses
        .iter()
        .map(|&d| b_big + (t_big - b_big) / (1.0 + (d / true_ic50).powf(true_slope)))
        .collect();
    let fit_big = fit_4pl_hill(&doses, &y_big).expect("large-scale 4PL fit");
    assert!(((fit_big.bottom - b_big) / (t_big - b_big)).abs() < 1e-3);
    assert!(((fit_big.top - t_big) / (t_big - b_big)).abs() < 1e-3);
    assert!(((fit_big.ic50 - true_ic50) / true_ic50).abs() < 1e-3);
    assert!(((fit_big.hill_slope - true_slope) / true_slope).abs() < 1e-3);
    assert!(fit_big.r_squared > 0.9999);

    // 3. Near-flat curve around large offset (relative flatness guard).
    let y_near_flat: Vec<f64> = (0..doses.len())
        .map(|i| 1e6 + if i % 2 == 0 { 1e-8 } else { -1e-8 })
        .collect();
    let fit_flat = fit_4pl_hill(&doses, &y_near_flat).expect("near-flat 4PL fit");
    assert!((fit_flat.top - fit_flat.bottom).abs() < 1e-12);
    assert_eq!(fit_flat.r_squared, 0.0);

    // 4. Replicate-only variance (identical dose means): never negative R^2.
    let mut rep_doses = Vec::new();
    let mut rep_y = Vec::new();
    for &d in &doses[0..6] {
        for &eps in &[-2.0, 0.0, 2.0] {
            rep_doses.push(d);
            rep_y.push(50.0 + eps);
        }
    }
    let fit_rep = fit_4pl_hill(&rep_doses, &rep_y).expect("replicate-only variance");
    assert!(fit_rep.r_squared >= 0.0 && fit_rep.r_squared <= 1e-12);
    assert!((fit_rep.bottom - 50.0).abs() < 1e-9);
    assert!((fit_rep.top - 50.0).abs() < 1e-9);
}

#[test]
fn fit_4pl_hill_and_apply_dose_response_prevent_runaway_on_noisy_flat_partial_and_outliers() {
    let theme = Theme::ultraplot();

    // 1. Noisy flat curve (no real dose-response): falls back to constant mean, no runaway.
    let flat_doses: Vec<f64> = (0..8)
        .flat_map(|i| {
            let d = 10.0_f64.powf(i as f64 - 3.0);
            [d, d, d]
        })
        .collect();
    let noise = [
        1.4, -1.8, 0.5, -0.9, 1.7, -0.6, 0.8, -1.2, 0.3, -1.5, 1.1, 0.2, 1.6, -0.7, -1.0, 0.4,
        -1.3, 1.2, -0.5, 0.9, -0.2, 1.0, -1.4, 0.6,
    ];
    let flat_y: Vec<f64> = noise.iter().map(|&e| 50.0 + e).collect();
    let fit_noisy_flat = fit_4pl_hill(&flat_doses, &flat_y).expect("noisy flat fit");
    assert_eq!(fit_noisy_flat.r_squared, 0.0);
    assert!((fit_noisy_flat.bottom - fit_noisy_flat.top).abs() < 1e-12);
    assert!((fit_noisy_flat.bottom - 50.0).abs() < 1.0);

    let mut ax_flat = fresh_axes();
    let curves_flat = vec![DoseCurveInput::new("FlatNoise", flat_doses, flat_y)];
    apply_dose_response(
        &mut ax_flat,
        &curves_flat,
        &DoseResponseConfig::default(),
        &theme,
    )
    .expect("apply_dose_response flat");
    let (ymin_f, ymax_f) = ax_flat.config.ylim.expect("ylim set");
    assert!(
        ymin_f > 45.0 && ymax_f < 55.0,
        "flat ylim blown up: ({ymin_f}, {ymax_f})"
    );
    // No dashed IC50 drop line on a flat constant fit.
    assert!(!ax_flat.series.iter().any(|s| matches!(
        s,
        SeriesSpec::Line {
            linestyle: LineStyle::Dashed,
            ..
        }
    )));

    // 2a. Partial curve with small observed drop (true IC50 far above max dose):
    // tightened bounds prevent bottom/IC50 runaway and keep ylim tight around data.
    let partial_doses: Vec<f64> = [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0]
        .iter()
        .map(|&u| 10.0_f64.powf(u))
        .collect();
    let partial_y: Vec<f64> = partial_doses
        .iter()
        .map(|&d| 0.0 + 100.0 / (1.0 + (d / 5.0).powf(1.2)))
        .collect();
    let fit_partial = fit_4pl_hill(&partial_doses, &partial_y).expect("partial curve fit");
    assert!(fit_partial.r_squared > 0.99);
    assert!(fit_partial.ic50 >= 10.0_f64.powf(-5.0) && fit_partial.ic50 <= 10.0_f64.powf(2.0));
    assert!(fit_partial.bottom >= 50.0 && fit_partial.top <= 130.0);

    let mut ax_partial = fresh_axes();
    let curves_partial = vec![DoseCurveInput::new(
        "Partial",
        partial_doses.clone(),
        partial_y.clone(),
    )];
    apply_dose_response(
        &mut ax_partial,
        &curves_partial,
        &DoseResponseConfig::default(),
        &theme,
    )
    .expect("apply_dose_response partial");
    let (ymin_p, ymax_p) = ax_partial.config.ylim.expect("partial ylim");
    assert!(
        ymin_p > 55.0 && ymax_p < 110.0,
        "partial ylim was squashed by extrapolated asymptotes: ({ymin_p}, {ymax_p})"
    );

    // 2b. Shallow partial curve whose recovered IC50 genuinely lies above x_right (~1.995):
    // apply_dose_response must base ylim on observed+evaluated range (not bottom ~ 0)
    // and omit the out-of-range dashed IC50 drop line.
    let shallow_y: Vec<f64> = partial_doses
        .iter()
        .map(|&d| 0.0 + 100.0 / (1.0 + (d / 3.0).powf(0.35)))
        .collect();
    let fit_shallow = fit_4pl_hill(&partial_doses, &shallow_y).expect("shallow partial fit");
    assert!(fit_shallow.r_squared > 0.999);
    assert!(
        fit_shallow.ic50 > 10.0_f64.powf(0.30),
        "expected out-of-range IC50 > x_right, got {}",
        fit_shallow.ic50
    );

    let mut ax_shallow = fresh_axes();
    let curves_shallow = vec![DoseCurveInput::new("Shallow", partial_doses, shallow_y)];
    apply_dose_response(
        &mut ax_shallow,
        &curves_shallow,
        &DoseResponseConfig::default(),
        &theme,
    )
    .expect("apply_dose_response shallow");
    let (ymin_s, ymax_s) = ax_shallow.config.ylim.expect("shallow ylim");
    assert!(
        ymin_s > 40.0 && ymax_s < 105.0,
        "shallow partial ylim pulled down by bottom asymptote: ({ymin_s}, {ymax_s})"
    );
    assert!(!ax_shallow.series.iter().any(|s| matches!(
        s,
        SeriesSpec::Line {
            linestyle: LineStyle::Dashed,
            ..
        }
    )));
    assert!(ax_shallow.annotations[0].text.contains('>'));

    // 3. Replicate outlier does not corrupt aggregated-mean seeding or blow up asymptotes.
    let log_doses = [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0];
    let mut out_doses = Vec::new();
    let mut out_y = Vec::new();
    for (idx, &u) in log_doses.iter().enumerate() {
        let d = 10.0_f64.powf(u);
        let clean = 10.0 + 90.0 / (1.0 + (d / 0.1).powf(1.3));
        for rep in 0..3 {
            out_doses.push(d);
            let val = if idx == 0 && rep == 0 {
                clean + 80.0 // single upward replicate outlier
            } else {
                clean
            };
            out_y.push(val);
        }
    }
    let fit_out = fit_4pl_hill(&out_doses, &out_y).expect("outlier curve fit");
    assert!(
        fit_out.r_squared > 0.65,
        "outlier R^2 = {}",
        fit_out.r_squared
    );
    assert!(
        fit_out.ic50 > 0.02 && fit_out.ic50 < 0.5,
        "outlier corrupted IC50: {}",
        fit_out.ic50
    );
    assert!(fit_out.bottom > -20.0 && fit_out.top < 200.0);

    // 4. Legitimate noisy 4PL curve still fits accurately without falsely reverting to constant.
    let mut noisy_doses = Vec::new();
    let mut noisy_y = Vec::new();
    let rep_noise = [-8.0, 3.0, 5.0];
    for (idx, &u) in log_doses.iter().enumerate() {
        let d = 10.0_f64.powf(u);
        let clean = 10.0 + 90.0 / (1.0 + (d / 0.25).powf(1.2));
        for (r, &eps) in rep_noise.iter().enumerate() {
            noisy_doses.push(d);
            let sign = if (idx + r) % 2 == 0 { 1.0 } else { -1.0 };
            noisy_y.push(clean + sign * eps);
        }
    }
    let fit_legit = fit_4pl_hill(&noisy_doses, &noisy_y).expect("legitimate noisy fit");
    assert!(
        fit_legit.r_squared > 0.90,
        "legit R^2 = {}",
        fit_legit.r_squared
    );
    assert!(
        ((fit_legit.ic50 - 0.25) / 0.25).abs() < 0.15,
        "legit noisy IC50 = {}",
        fit_legit.ic50
    );
}

#[test]
fn run_lm_4pl_active_set_descends_along_clamped_bound() {
    // True curve has bottom = -0.3 (below lower bound 0.0), top = 1.0, u0 = 0.2, h = 1.5.
    // Starting pinned at bottom = 0.0 with wrong top/u0/h, active-set LM must descend
    // along the free variables without stalling at lambda = 1e12.
    let u_vals: Vec<f64> = (-3..=3).map(|k| k as f64 * 0.5).collect();
    let y_vals: Vec<f64> = u_vals
        .iter()
        .map(|&u| eval_4pl_log10(u, -0.3, 1.0, 0.2, 1.5))
        .collect();

    let seed = [0.0, 0.4, -1.2, 0.5];
    let init_ssr: f64 = u_vals
        .iter()
        .zip(y_vals.iter())
        .map(|(&u, &y)| {
            let r = y - eval_4pl_log10(u, seed[0], seed[1], seed[2], seed[3]);
            r * r
        })
        .sum();

    let (theta, final_ssr) = run_lm_4pl(&u_vals, &y_vals, seed, (-2.5, 2.5), (0.0, 1.5));
    assert!(
        final_ssr < 0.25 * init_ssr,
        "active-set LM stalled: init_ssr={init_ssr}, final_ssr={final_ssr}, theta={theta:?}"
    );
    assert!(
        (theta[0] - 0.0).abs() < 1e-9,
        "bottom should stay at bound 0.0"
    );
    assert!(
        theta[1] > 0.85,
        "top should move toward 1.0, got {}",
        theta[1]
    );
    assert!(
        (theta[2] - 0.2).abs() < 0.5,
        "u0 should move toward 0.2, got {}",
        theta[2]
    );
}
