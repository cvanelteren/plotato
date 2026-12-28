use super::hypothesis::{erfc_nonneg, regularized_incomplete_beta_pair};
use super::*;
use crate::scale::ScaleKind;
use crate::spec::GridCell;
use crate::spec::{AxesSpec, SeriesSpec};
use plotato_style::Theme;
use std::f64::consts::PI;
use std::f64::consts::SQRT_2;

#[test]
fn welch_ttest_matches_textbook_and_scipy_values() {
    // Case 1: Balanced samples with unequal variance (SciPy reference: p = 0.0077586112)
    let a1 = [
        27.5, 21.0, 19.0, 23.6, 17.0, 17.9, 16.9, 20.1, 21.9, 22.6, 23.1, 19.6, 19.0, 21.7, 21.4,
    ];
    let b1 = [
        27.1, 22.0, 20.8, 23.4, 23.4, 23.5, 25.8, 22.0, 24.8, 20.2, 21.9, 24.2, 22.9, 23.7, 24.2,
    ];
    let p1 = welch_ttest_pvalue(&a1, &b1).expect("valid Welch p-value");
    assert!(
        (p1 - 0.007_758_611_218_291_672).abs() < 1e-6,
        "case 1 expected ~0.0077586, got {p1}"
    );

    // Case 2: Unequal sample sizes and variances (SciPy reference: p = 0.0359722710)
    let a2 = [19.8, 20.4, 19.6, 17.8, 18.5, 18.9, 18.3, 18.9, 19.5, 22.0];
    let b2 = [
        28.2, 26.6, 20.1, 23.3, 25.2, 22.1, 17.7, 27.6, 20.6, 13.7, 23.2, 17.5, 20.6, 18.0, 23.9,
        21.6, 24.3, 20.4, 24.0, 13.2,
    ];
    let p2 = welch_ttest_pvalue(&a2, &b2).expect("valid Welch p-value");
    assert!(
        (p2 - 0.035_972_271_029_796_85).abs() < 1e-6,
        "case 2 expected ~0.0359723, got {p2}"
    );

    // Case 3: Small sample sizes (n1=3, n2=4; SciPy reference: p = 0.0097609612)
    let a3 = [1.0, 2.0, 3.0];
    let b3 = [4.0, 5.5, 6.0, 7.5];
    let p3 = welch_ttest_pvalue(&a3, &b3).expect("valid Welch p-value");
    assert!(
        (p3 - 0.009_760_961_159_941_135).abs() < 1e-6,
        "case 3 expected ~0.0097610, got {p3}"
    );

    // Case 4: Identical groups => p = 1.0
    let a4 = [1.0, 2.0, 3.0, 4.0];
    let p4 = welch_ttest_pvalue(&a4, &a4).expect("identical groups");
    assert!(
        (p4 - 1.0).abs() < 1e-12,
        "identical groups expected 1.0, got {p4}"
    );

    // Case 5: Extreme tail significance (SciPy reference: p = 2.407933e-18)
    let a5 = [10.1, 10.2, 9.9, 10.0, 10.3, 9.8, 10.1, 10.0];
    let b5 = [15.0, 15.2, 14.8, 15.1, 14.9, 15.3, 15.0, 14.9];
    let p5 = welch_ttest_pvalue(&a5, &b5).expect("extreme tail p-value");
    assert!(
        ((p5 - 2.407_932_997_155_14e-18) / 2.407_932_997_155_14e-18).abs() < 1e-4,
        "case 5 expected ~2.4079e-18, got {p5:e}"
    );
}

#[test]
fn welch_ttest_handles_nan_inf_and_degenerate_inputs() {
    assert!(welch_ttest_pvalue(&[], &[1.0, 2.0]).is_none());
    assert!(welch_ttest_pvalue(&[1.0], &[1.0, 2.0]).is_none());
    assert!(welch_ttest_pvalue(&[f64::NAN, 1.0], &[2.0, 3.0]).is_none());

    // Ignores NaN / Inf cleanly and matches filtered samples.
    let a_dirty = [1.0, f64::NAN, 2.0, f64::INFINITY, 3.0];
    let b_dirty = [4.0, 5.5, f64::NEG_INFINITY, 6.0, 7.5];
    let p_dirty = welch_ttest_pvalue(&a_dirty, &b_dirty).expect("filtered p-value");
    let p_clean = welch_ttest_pvalue(&[1.0, 2.0, 3.0], &[4.0, 5.5, 6.0, 7.5]).unwrap();
    assert!((p_dirty - p_clean).abs() < 1e-12);

    // Zero-variance groups: identical constants => 1.0, distinct constants => 0.0.
    assert_eq!(
        welch_ttest_pvalue(&[5.0, 5.0, 5.0], &[5.0, 5.0, 5.0]),
        Some(1.0)
    );
    assert_eq!(
        welch_ttest_pvalue(&[5.0, 5.0, 5.0], &[6.0, 6.0, 6.0]),
        Some(0.0)
    );
}

#[test]
fn mann_whitney_exact_ties_and_asymptotic_accuracy() {
    // Exact small-sample separated (n1=5, n2=5): 2 / C(10,5) = 2/252 = 0.0079365079
    let p_sep = mann_whitney_u_pvalue(&[1.0, 2.0, 3.0, 4.0, 5.0], &[6.0, 7.0, 8.0, 9.0, 10.0])
        .expect("exact separated");
    assert!(
        (p_sep - 2.0 / 252.0).abs() < 1e-12,
        "exact separated expected {}, got {p_sep}",
        2.0 / 252.0
    );

    // Exact small-sample overlapping (n1=4, n2=5; SciPy exact reference: 52/126 = 0.4126984127)
    let p_ov = mann_whitney_u_pvalue(&[1.0, 3.0, 5.0, 7.0], &[2.0, 4.0, 6.0, 8.0, 9.0])
        .expect("exact overlap");
    assert!(
        (p_ov - 52.0 / 126.0).abs() < 1e-12,
        "exact overlap expected {}, got {p_ov}",
        52.0 / 126.0
    );

    // Tie-corrected continuity-corrected normal approximation (SciPy reference: 0.0621104744)
    let a_ties = [1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 4.0, 5.0];
    let b_ties = [2.0, 3.0, 4.0, 5.0, 5.0, 6.0, 6.0, 7.0];
    let p_ties = mann_whitney_u_pvalue(&a_ties, &b_ties).expect("tied MWU");
    assert!(
        (p_ties - 0.062_110_474_423_939_81).abs() < 1e-6,
        "tied MWU expected ~0.0621105, got {p_ties}"
    );

    // Large sample asymptotic (n1=25, n2=25; SciPy reference: 0.0179257774)
    let a_lg: Vec<f64> = (0..25).map(|i| (2 * i) as f64).collect();
    let b_lg: Vec<f64> = (0..25).map(|i| (2 * i) as f64 + 10.5).collect();
    let p_lg = mann_whitney_u_pvalue(&a_lg, &b_lg).expect("large MWU");
    assert!(
        (p_lg - 0.017_925_777_357_406_476).abs() < 1e-6,
        "large MWU expected ~0.0179258, got {p_lg}"
    );

    // All values identical => variance is 0 => p = 1.0 (no division by zero).
    assert_eq!(
        mann_whitney_u_pvalue(&[3.0, 3.0, 3.0], &[3.0, 3.0, 3.0]),
        Some(1.0)
    );
    // Empty or all-NaN returns None.
    assert!(mann_whitney_u_pvalue(&[], &[1.0, 2.0]).is_none());
    assert!(mann_whitney_u_pvalue(&[f64::NAN], &[1.0]).is_none());
}

#[test]
fn format_pvalue_stars_and_scientific_thresholds() {
    assert_eq!(format_pvalue_stars(0.25), "ns");
    assert_eq!(format_pvalue_stars(0.05), "ns");
    assert_eq!(format_pvalue_stars(0.049), "*");
    assert_eq!(format_pvalue_stars(0.01), "*");
    assert_eq!(format_pvalue_stars(0.0099), "**");
    assert_eq!(format_pvalue_stars(0.001), "**");
    assert_eq!(format_pvalue_stars(0.0009), "***");
    assert_eq!(format_pvalue_stars(1e-4), "***");
    assert_eq!(format_pvalue_stars(9.9e-5), "****");
    assert_eq!(format_pvalue_stars(0.0), "****");
    assert_eq!(format_pvalue_stars(f64::NAN), "ns");
    assert_eq!(format_pvalue_stars(-0.01), "ns");

    assert_eq!(format_pvalue_scientific(0.423), "p = 0.42");
    assert_eq!(format_pvalue_scientific(0.0456), "p = 0.046");
    assert_eq!(format_pvalue_scientific(0.00421), "p = 0.0042");
    assert_eq!(format_pvalue_scientific(1.234e-4), "p = 1.23e-4");
    assert_eq!(format_pvalue_scientific(9.999e-5), "p = 1.00e-4");
    assert_eq!(format_pvalue_scientific(0.0), "p < 1e-300");
    assert_eq!(format_pvalue_scientific(f64::NAN), "p = NaN");
}

#[test]
fn pack_bracket_levels_is_non_overlapping_and_span_ordered() {
    // Empty input.
    assert!(pack_bracket_levels(&[]).is_empty());

    // Disjoint intervals share tier 0; spanning interval goes to tier 1.
    let pairs = [(0.0, 3.0), (0.0, 1.0), (2.0, 3.0)];
    let levels = pack_bracket_levels(&pairs);
    assert_eq!(levels, vec![1, 0, 0]);

    // Reversed endpoints are normalized; adjacent intervals sharing x=1 do not collide.
    let adj = [(2.0, 0.0), (1.0, 0.0), (1.0, 2.0)];
    let adj_levels = pack_bracket_levels(&adj);
    assert_eq!(adj_levels[1], 0);
    assert_eq!(adj_levels[2], 1);
    assert_eq!(adj_levels[0], 2);

    // General invariant check: no two intervals assigned the same tier overlap.
    let many = [
        (0.0, 4.0),
        (0.0, 1.0),
        (1.0, 2.0),
        (2.0, 3.0),
        (3.0, 4.0),
        (0.0, 2.0),
        (2.0, 4.0),
        (1.0, 3.0),
    ];
    let many_levels = pack_bracket_levels(&many);
    for i in 0..many.len() {
        for j in (i + 1)..many.len() {
            if many_levels[i] == many_levels[j] {
                let (a_lo, a_hi) = (many[i].0.min(many[i].1), many[i].0.max(many[i].1));
                let (b_lo, b_hi) = (many[j].0.min(many[j].1), many[j].0.max(many[j].1));
                assert!(
                    a_hi < b_lo || b_hi < a_lo,
                    "intervals {:?} and {:?} overlapped on tier {}",
                    many[i],
                    many[j],
                    many_levels[i]
                );
            }
        }
    }
}

fn test_axes() -> AxesSpec {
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
fn apply_stat_brackets_emits_u_polylines_labels_and_expands_ylim() {
    let theme = Theme::default();
    let mut ax = test_axes();
    ax.add_bar(vec![0.0, 1.0, 2.0], vec![4.0, 8.0, 10.0], 0.6, None, &theme);

    let brackets = vec![
        StatBracket::with_pvalue(0.0, 2.0, 2e-5),
        StatBracket::with_pvalue(0.0, 1.0, 0.008),
        StatBracket::with_pvalue(1.0, 2.0, 0.25),
    ];
    let cfg = StatBracketConfig::default();
    apply_stat_brackets(&mut ax, &brackets, &cfg, &theme);

    // 1 bar series + 3 bracket polyline series.
    assert_eq!(ax.series.len(), 4);
    assert_eq!(ax.annotations.len(), 3);

    // Verify each bracket is a 4-point inverted-U polyline (tips below horizontal bar).
    for series in &ax.series[1..] {
        match series {
            SeriesSpec::Line { x, y, .. } => {
                assert_eq!(x.len(), 4);
                assert_eq!(y.len(), 4);
                assert_eq!(x[0], x[1]);
                assert_eq!(x[2], x[3]);
                assert!(x[0] < x[3]);
                assert_eq!(y[0], y[3]);
                assert_eq!(y[1], y[2]);
                assert!(y[1] > y[0], "horizontal bar must sit above downward tips");
                assert!(y[0] > 10.0, "tips must clear the highest bar (10.0)");
            }
            other => panic!("expected SeriesSpec::Line for bracket, got {other:?}"),
        }
    }

    // Verify centered annotation texts and vertical ordering.
    assert_eq!(ax.annotations[0].text, "****");
    assert_eq!(ax.annotations[1].text, "**");
    assert_eq!(ax.annotations[2].text, "ns");
    assert!((ax.annotations[0].x - 1.0).abs() < 1e-12);
    assert!((ax.annotations[1].x - 0.5).abs() < 1e-12);
    assert!((ax.annotations[2].x - 1.5).abs() < 1e-12);
    assert!(ax.annotations[0].y > ax.annotations[2].y);
    assert!(ax.annotations[2].y > ax.annotations[1].y);

    // Auto-expanded ylim must clear the highest label and keep bar baseline at 0.
    let (ylo, yhi) = ax.config.ylim.expect("ylim should be auto-expanded");
    assert_eq!(ylo, 0.0);
    assert!(yhi > ax.annotations[0].y);
}

#[test]
fn apply_stat_brackets_hide_ns_and_log_scale_work_cleanly() {
    let theme = Theme::default();
    let mut ax = test_axes();
    ax.config.yscale = ScaleKind::Log { base: 10.0 };
    ax.add_scatter(vec![0.0, 1.0, 2.0], vec![1.0, 10.0, 100.0], None, &theme);

    let brackets = vec![
        StatBracket::with_pvalue(0.0, 1.0, 0.42),
        StatBracket::with_pvalue(0.0, 2.0, 0.002),
        StatBracket::with_label(f64::NAN, 1.0, "*"),
    ];
    let cfg = StatBracketConfig {
        hide_ns: true,
        pvalue_format: PValueFormat::Scientific,
        ..Default::default()
    };
    apply_stat_brackets(&mut ax, &brackets, &cfg, &theme);

    // Only the significant finite bracket is emitted (1 scatter + 1 bracket).
    assert_eq!(ax.series.len(), 2);
    assert_eq!(ax.annotations.len(), 1);
    assert_eq!(ax.annotations[0].text, "p = 0.0020");

    let (ylo, yhi) = ax.config.ylim.expect("log ylim expanded");
    assert!(ylo > 0.0 && ylo < 1.0);
    assert!(yhi > 100.0 && yhi > ax.annotations[0].y);
}

#[test]
fn apply_stat_brackets_from_samples_explicit_y_and_empty_inputs() {
    let theme = Theme::default();
    let mut ax = test_axes();
    // Empty brackets on empty axes is a clean no-op.
    apply_stat_brackets(&mut ax, &[], &StatBracketConfig::default(), &theme);
    assert!(ax.series.is_empty());
    assert!(ax.annotations.is_empty());

    // Construct directly from raw samples and explicit y override.
    let ctrl = [10.0, 10.4, 9.8, 10.2, 10.1, 9.9];
    let treat = [14.1, 14.5, 13.8, 14.2, 14.0, 14.4];
    let br = StatBracket::from_samples(0.0, 1.0, &ctrl, &treat, StatTestKind::WelchT)
        .expect("welch bracket")
        .at_y(16.0);
    let cfg = StatBracketConfig {
        pvalue_format: PValueFormat::Both,
        ..Default::default()
    };
    apply_stat_brackets(&mut ax, &[br], &cfg, &theme);

    assert_eq!(ax.series.len(), 1);
    assert_eq!(ax.annotations.len(), 1);
    assert!(ax.annotations[0].text.starts_with("**** (p = "));
    if let SeriesSpec::Line { y, .. } = &ax.series[0] {
        assert!((y[1] - 16.0).abs() < 1e-12);
    } else {
        panic!("expected bracket line series");
    }
}

#[test]
fn apply_stat_brackets_log_and_inverse_bar_scales_do_not_collapse() {
    let theme = Theme::default();

    // Log10 vertical bar chart: default bar base=0.0 must not collapse y-bounds.
    let mut ax_log = test_axes();
    ax_log.config.yscale = ScaleKind::Log { base: 10.0 };
    ax_log.add_bar(
        vec![0.0, 1.0, 2.0],
        vec![10.0, 100.0, 1000.0],
        0.6,
        None,
        &theme,
    );
    let brackets = vec![
        StatBracket::with_pvalue(0.0, 1.0, 0.01),
        StatBracket::with_pvalue(0.0, 2.0, 1e-4),
    ];
    apply_stat_brackets(
        &mut ax_log,
        &brackets,
        &StatBracketConfig::default(),
        &theme,
    );

    assert_eq!(ax_log.series.len(), 3);
    assert_eq!(ax_log.annotations.len(), 2);
    for series in &ax_log.series[1..] {
        if let SeriesSpec::Line { y, .. } = series {
            assert!(
                y[0] > 1000.0 && y[1] > y[0],
                "log bar bracket must sit above 1000.0, got tips={} bar={}",
                y[0],
                y[1]
            );
        } else {
            panic!("expected bracket line");
        }
    }
    let (ylo, yhi) = ax_log.config.ylim.expect("log bar ylim");
    assert!(
        ylo > 0.0 && ylo < 10.0,
        "log ylim lower must be >0, got {ylo}"
    );
    assert!(
        yhi > 1000.0 && yhi > ax_log.annotations[1].y,
        "log ylim upper must clear labels, got {yhi}"
    );

    // Scatter with non-positive points on log scale ignores <=0 points.
    let mut ax_mixed = test_axes();
    ax_mixed.config.yscale = ScaleKind::Log { base: 10.0 };
    ax_mixed.add_scatter(
        vec![0.0, 1.0, 2.0, 3.0],
        vec![-5.0, 0.0, 10.0, 500.0],
        None,
        &theme,
    );
    apply_stat_brackets(
        &mut ax_mixed,
        &[StatBracket::with_label(2.0, 3.0, "*")],
        &StatBracketConfig::default(),
        &theme,
    );
    if let SeriesSpec::Line { y, .. } = &ax_mixed.series[1] {
        assert!(
            y[1] > 500.0,
            "mixed log bracket must clear 500.0, got {}",
            y[1]
        );
    }
    let (mlo, mhi) = ax_mixed.config.ylim.expect("mixed log ylim");
    assert!(mlo > 0.0 && mhi > 500.0);

    // Inverse y-scale vertical bar chart: base=0.0 is scale-invalid and must be skipped.
    let mut ax_inv = test_axes();
    ax_inv.config.yscale = ScaleKind::Inverse;
    ax_inv.add_bar(vec![0.0, 1.0], vec![1.0, 2.0], 0.6, None, &theme);
    apply_stat_brackets(
        &mut ax_inv,
        &[StatBracket::with_label(0.0, 1.0, "**")],
        &StatBracketConfig::default(),
        &theme,
    );
    assert_eq!(
        ax_inv.series.len(),
        2,
        "inverse bar bracket must be emitted"
    );
    assert_eq!(ax_inv.annotations.len(), 1);
    if let SeriesSpec::Line { y, .. } = &ax_inv.series[1] {
        assert!(y[1] > 2.0 && y[1].is_finite(), "inverse bar y={}", y[1]);
    }
    let (ilo, ihi) = ax_inv.config.ylim.expect("inverse bar ylim");
    assert!(ilo > 0.0 && ihi > 2.0 && ihi > ax_inv.annotations[0].y);
}

#[test]
fn welch_ttest_handles_extreme_magnitudes_without_overflow_or_underflow() {
    let a_ref = [1.0, 2.0, 3.0];
    let b_ref = [4.0, 5.5, 6.0, 7.5];
    let p_ref = welch_ttest_pvalue(&a_ref, &b_ref).expect("reference p-value");

    for &scale in &[
        1e-300, 1e-200, 1e-100, 1e-82, 1e-80, 1e80, 1e100, 1e200, 1e300,
    ] {
        let a: Vec<f64> = a_ref.iter().map(|&v| v * scale).collect();
        let b: Vec<f64> = b_ref.iter().map(|&v| v * scale).collect();
        let p = welch_ttest_pvalue(&a, &b)
            .unwrap_or_else(|| panic!("expected Some(p) at scale {scale:e}"));
        assert!(
            (p - p_ref).abs() < 1e-12,
            "scale {scale:e}: expected {p_ref}, got {p}"
        );
    }

    // Subnormal scale still produces a finite, accurate p-value.
    let sub_scale = 1e-315;
    let a_sub: Vec<f64> = a_ref.iter().map(|&v| v * sub_scale).collect();
    let b_sub: Vec<f64> = b_ref.iter().map(|&v| v * sub_scale).collect();
    let p_sub = welch_ttest_pvalue(&a_sub, &b_sub).expect("subnormal Welch p-value");
    assert!(
        (p_sub - p_ref).abs() < 1e-5,
        "subnormal scale expected ~{p_ref}, got {p_sub}"
    );
}

#[test]
fn pack_bracket_levels_handles_extreme_x_scales_and_prevents_tier_inversion() {
    // Picomolar scale: disjoint intervals share tier 0, touching intervals separate.
    let pico_disjoint = [(1e-12, 2e-12), (3e-12, 4e-12), (5e-12, 6e-12)];
    assert_eq!(pack_bracket_levels(&pico_disjoint), vec![0, 0, 0]);
    let pico_touching = [(1e-12, 2e-12), (2e-12, 3e-12)];
    assert_eq!(pack_bracket_levels(&pico_touching), vec![0, 1]);

    // Large-scale Unix timestamps (~1.7e9): 1-ULP noise at shared endpoint still overlaps,
    // while 1-second disjoint brackets still pack onto tier 0.
    let ts0 = 1_700_000_000.0;
    let ts_jitter = [
        (ts0, ts0 + 86_400.0),
        (ts0 + 86_400.0 + 3e-7, ts0 + 172_800.0 + 3e-7),
    ];
    assert_eq!(pack_bracket_levels(&ts_jitter), vec![0, 1]);
    let ts_disjoint = [(ts0, ts0 + 1.0), (ts0 + 2.0, ts0 + 3.0)];
    assert_eq!(pack_bracket_levels(&ts_disjoint), vec![0, 0]);

    // All-zero fallback still separates overlapping degenerate intervals.
    assert_eq!(pack_bracket_levels(&[(0.0, 0.0), (0.0, 0.0)]), vec![0, 1]);

    // Tier inversion regression cases: wider overlapping bracket must sit ABOVE narrower one.
    let inv1 = [(0.0, 1.0), (1.0, 3.0), (2.0, 5.0)];
    assert_eq!(pack_bracket_levels(&inv1), vec![0, 1, 2]);

    let inv2 = [(0.0, 1.0), (1.0, 2.0), (1.2, 2.8)];
    assert_eq!(pack_bracket_levels(&inv2), vec![0, 1, 2]);

    // Endpoint-touching chain retains compact alternating [0, 1, 0, 1] packing.
    let chain = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0)];
    assert_eq!(pack_bracket_levels(&chain), vec![0, 1, 0, 1]);
}

#[test]
fn incomplete_beta_large_df_and_erfc_overflow_are_accurate() {
    // erfc_nonneg must never overflow to NaN for large finite x.
    for &x in &[27.5, 100.0, 1e155, f64::MAX] {
        let v = erfc_nonneg(x);
        assert_eq!(v, 0.0, "erfc_nonneg({x:e}) expected 0.0, got {v}");
    }

    // Compare two-sided Student's t survival probability I_{df/(df+t^2)}(df/2, 1/2)
    // against the asymptotic expansion erfc(t/sqrt(2)) + t*(t^2+1)/(2*sqrt(2*pi)*df)*exp(-t^2/2).
    for &df in &[1e8_f64, 1e12, 1e15, 1e20] {
        for &t in &[0.5_f64, 1.0, 2.0, 5.0, 10.0] {
            let t2 = t * t;
            let denom = df + t2;
            let x = df / denom;
            let one_minus_x = t2 / denom;
            let p = regularized_incomplete_beta_pair(0.5 * df, 0.5, x, one_minus_x);
            let normal = erfc_nonneg(t / SQRT_2);
            let corr = t * (t2 + 1.0) * (-0.5 * t2).exp() / (2.0 * (2.0 * PI).sqrt() * df);
            let expected = normal + corr;
            let rel_err = (p - expected).abs() / expected;
            // O((t^4 / (4*df))^2) bounds the omitted second-order Student-t expansion term;
            // for df >= 1e12 this enforces < 1e-12 relative error.
            let tol = 1e-12_f64.max((t2 * t2 / (4.0 * df)).powi(2));
            assert!(
                p.is_finite() && rel_err <= tol,
                "df={df:e} t={t}: got {p:e}, expected {expected:e}, rel_err={rel_err:e}, tol={tol:e}"
            );
        }
    }
}

#[test]
fn mann_whitney_large_n_ties_preserve_exact_precision() {
    // All-tied N = 500_010 previously bypassed var_u <= 0 due to f64 t^3 rounding.
    let a_all = vec![7.0; 250_005];
    let b_all = vec![7.0; 250_005];
    assert_eq!(mann_whitney_u_pvalue(&a_all, &b_all), Some(1.0));

    // Heavily tied sparse arrays: 250_000 zeros + 10 ones vs 250_000 zeros.
    let mut a_sparse = vec![0.0; 250_010];
    for v in a_sparse.iter_mut().skip(250_000) {
        *v = 1.0;
    }
    let b_sparse = vec![0.0; 250_000];
    let p = mann_whitney_u_pvalue(&a_sparse, &b_sparse).expect("sparse tied MWU");

    // Closed-form exact variance via u128:
    let n1: u128 = 250_010;
    let n2: u128 = 250_000;
    let n: u128 = n1 + n2;
    let t0: u128 = 500_000;
    let t1: u128 = 10;
    let var_num = n * (n * n - 1) - (t0 * (t0 * t0 - 1) + t1 * (t1 * t1 - 1));
    let var_u =
        ((n1 as f64) * (n2 as f64) / 12.0) * ((var_num as f64) / ((n as f64) * ((n - 1) as f64)));
    let diff = 1_250_000.0;
    let z = (diff - 0.5) / var_u.sqrt();
    let expected = erfc_nonneg(z / SQRT_2);
    assert!(
        (p - expected).abs() < 1e-13,
        "sparse tied MWU expected {expected:e}, got {p:e}"
    );
}

#[test]
fn apply_stat_brackets_packs_scale_invalid_explicit_y_and_centers_nonlinear_x() {
    let theme = Theme::default();

    // Explicit-y brackets with scale-invalid y (<=0 on Log scale) must be packed,
    // not dropped onto tier 0 colliding with auto-placed brackets.
    let mut ax = test_axes();
    ax.config.yscale = ScaleKind::Log { base: 10.0 };
    ax.add_scatter(vec![0.0, 1.0], vec![1.0, 100.0], None, &theme);

    let brackets = vec![
        StatBracket::with_label(0.0, 1.0, "auto"),
        StatBracket::with_label(0.0, 1.0, "neg_y").at_y(-5.0),
        StatBracket::with_label(0.0, 1.0, "zero_y").at_y(0.0),
    ];
    apply_stat_brackets(&mut ax, &brackets, &StatBracketConfig::default(), &theme);

    assert_eq!(ax.series.len(), 4);
    let y_bars: Vec<f64> = ax.series[1..]
        .iter()
        .map(|s| match s {
            SeriesSpec::Line { y, .. } => y[1],
            _ => panic!("expected bracket line"),
        })
        .collect();
    assert!(
        y_bars[0] < y_bars[1] && y_bars[1] < y_bars[2],
        "invalid explicit-y brackets must pack onto distinct tiers, got {y_bars:?}"
    );

    // Nonlinear x-scale label centering: Log10 (1, 100) -> visual midpoint 10.0.
    let mut ax_logx = test_axes();
    ax_logx.config.xscale = ScaleKind::Log { base: 10.0 };
    ax_logx.add_scatter(vec![1.0, 100.0], vec![2.0, 5.0], None, &theme);
    apply_stat_brackets(
        &mut ax_logx,
        &[
            StatBracket::with_label(1.0, 100.0, "***"),
            StatBracket::with_label(-1.0, 100.0, "fallback"),
        ],
        &StatBracketConfig::default(),
        &theme,
    );
    assert_eq!(ax_logx.annotations.len(), 2);
    assert!(
        (ax_logx.annotations[0].x - 10.0).abs() < 1e-12,
        "log10 midpoint expected 10.0, got {}",
        ax_logx.annotations[0].x
    );
    assert!(
        (ax_logx.annotations[1].x - 49.5).abs() < 1e-12,
        "invalid log10 x fallback expected 49.5, got {}",
        ax_logx.annotations[1].x
    );

    // Power(0.5) x-scale (1, 9) -> visual midpoint 4.0.
    let mut ax_powx = test_axes();
    ax_powx.config.xscale = ScaleKind::Power {
        gamma: 0.5,
        inverse: false,
    };
    ax_powx.add_scatter(vec![1.0, 9.0], vec![2.0, 5.0], None, &theme);
    apply_stat_brackets(
        &mut ax_powx,
        &[StatBracket::with_label(1.0, 9.0, "*")],
        &StatBracketConfig::default(),
        &theme,
    );
    assert!(
        (ax_powx.annotations[0].x - 4.0).abs() < 1e-12,
        "sqrt xscale midpoint expected 4.0, got {}",
        ax_powx.annotations[0].x
    );

    // hide_ns must also hide negative p-values (treated as invalid/ns by formatters).
    let mut ax_negp = test_axes();
    ax_negp.add_scatter(vec![0.0, 1.0], vec![1.0, 2.0], None, &theme);
    let cfg_hide = StatBracketConfig {
        hide_ns: true,
        ..Default::default()
    };
    apply_stat_brackets(
        &mut ax_negp,
        &[
            StatBracket::with_pvalue(0.0, 1.0, -0.01),
            StatBracket::with_pvalue(0.0, 1.0, 0.01),
        ],
        &cfg_hide,
        &theme,
    );
    assert_eq!(
        ax_negp.series.len(),
        2,
        "negative p-value must be hidden under hide_ns"
    );
    assert_eq!(ax_negp.annotations.len(), 1);
    assert_eq!(ax_negp.annotations[0].text, "*");
}
