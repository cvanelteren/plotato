use super::*;

#[test]
fn linear_ticks_nice_steps_and_minors() {
    let res = compute_ticks(0.0, 1.0, &ScaleKind::Linear, 6);
    let vals: Vec<f64> = res.major.iter().map(|t| t.value).collect();
    assert_eq!(vals, vec![0.0, 0.2, 0.4, 0.6, 0.8, 1.0]);
    let labels: Vec<&str> = res.major.iter().map(|t| t.label.as_str()).collect();
    assert_eq!(labels, vec!["0", "0.2", "0.4", "0.6", "0.8", "1"]);
    // 4 subdivisions per 0.2 step => 3 minor ticks between each pair => 15 minors total
    assert_eq!(res.minor.len(), 15);
    assert!((res.minor[0] - 0.05).abs() < 1e-12);
}

#[test]
fn linear_ticks_2_5_step_and_negative_range() {
    let res = compute_ticks(-0.3, 0.7, &ScaleKind::Linear, 5);
    assert!(!res.major.is_empty());
    for t in &res.major {
        assert!(t.value >= -0.3 - 1e-12 && t.value <= 0.7 + 1e-12);
        assert!(!t.label.starts_with("-0") || t.label.starts_with("-0."));
    }
    assert!(res.major.iter().any(|t| t.value == 0.0 && t.label == "0"));
}

#[test]
fn linear_ticks_edge_cases() {
    let empty = compute_ticks(f64::NAN, 1.0, &ScaleKind::Linear, 5);
    assert!(empty.major.is_empty());

    let constant = compute_ticks(42.0, 42.0, &ScaleKind::Linear, 5);
    assert_eq!(constant.major.len(), 1);
    assert_eq!(constant.major[0].label, "42");

    let reversed = compute_ticks(10.0, 0.0, &ScaleKind::Linear, 6);
    assert_eq!(reversed.major.first().unwrap().value, 0.0);
    assert_eq!(reversed.major.last().unwrap().value, 10.0);
}

#[test]
fn log_ticks_decades_and_minors() {
    let res = compute_ticks(0.01, 10_000.0, &ScaleKind::Log { base: 10.0 }, 7);
    let vals: Vec<f64> = res.major.iter().map(|t| t.value).collect();
    assert_eq!(vals.len(), 7);
    assert_eq!(res.major[0].label, "0.01");
    assert_eq!(res.major[2].label, "1");
    assert_eq!(res.major[4].label, "100");
    assert_eq!(res.major[6].label, "10⁴");
    // 6 decades * 8 minors (2..=9) = 48 minor ticks
    assert_eq!(res.minor.len(), 48);
}

#[test]
fn log_ticks_extreme_decades_and_subdecade() {
    let huge = compute_ticks(1e-5, 1e6, &ScaleKind::Log { base: 10.0 }, 6);
    assert!(huge.major.len() <= 8);
    assert_eq!(huge.major[0].label, "10⁻⁴");
    assert!(huge.major.iter().any(|t| t.label == "1"));

    let sub = compute_ticks(2.0, 8.0, &ScaleKind::Log { base: 10.0 }, 5);
    assert!(sub.major.len() >= 2);
    assert!(sub.major.iter().all(|t| t.value >= 2.0 && t.value <= 8.0));
}

#[test]
fn symlog_ticks_span_negative_zero_positive() {
    let res = compute_ticks(
        -1000.0,
        1000.0,
        &ScaleKind::Symlog {
            linthresh: 1.0,
            linscale: 1.0,
            base: 10.0,
        },
        9,
    );
    let vals: Vec<f64> = res.major.iter().map(|t| t.value).collect();
    assert_eq!(
        vals,
        vec![-1000.0, -100.0, -10.0, -1.0, 0.0, 1.0, 10.0, 100.0, 1000.0]
    );
    assert!(!res.minor.is_empty());
}

#[test]
fn categorical_ticks_return_labels() {
    let cats = vec!["Alpha".into(), "Beta".into(), "Gamma".into()];
    let res = compute_ticks(-0.5, 2.5, &ScaleKind::Categorical(cats.clone()), 5);
    assert_eq!(res.major.len(), 3);
    assert_eq!(res.major[0].value, 0.0);
    assert_eq!(res.major[0].label, "Alpha");
    assert_eq!(res.major[2].value, 2.0);
    assert_eq!(res.major[2].label, "Gamma");
    assert_eq!(format_tick(1.0, &ScaleKind::Categorical(cats), 1.0), "Beta");
}

#[test]
fn datetime_ticks_days_months_hours() {
    // Days: 2024-01-01 to 2024-01-10
    let t0 = NaiveDate::from_ymd_opt(2024, 1, 1)
        .unwrap()
        .and_hms_opt(0, 0, 0)
        .unwrap()
        .and_utc()
        .timestamp() as f64;
    let t1 = NaiveDate::from_ymd_opt(2024, 1, 10)
        .unwrap()
        .and_hms_opt(0, 0, 0)
        .unwrap()
        .and_utc()
        .timestamp() as f64;
    let day_ticks = compute_ticks(t0, t1, &ScaleKind::DateTime, 5);
    assert!(day_ticks.major.len() >= 3);
    assert!(day_ticks.major[0].label.starts_with("2024-01-"));

    // Hours: 6 hours
    let h_ticks = compute_ticks(t0, t0 + 6.0 * 3600.0, &ScaleKind::DateTime, 4);
    assert!(h_ticks.major.len() >= 3);
    assert!(h_ticks.major[0].label.contains(':'));

    // Months: full year
    let t_yr = NaiveDate::from_ymd_opt(2025, 1, 1)
        .unwrap()
        .and_hms_opt(0, 0, 0)
        .unwrap()
        .and_utc()
        .timestamp() as f64;
    let m_ticks = compute_ticks(t0, t_yr, &ScaleKind::DateTime, 6);
    assert!(m_ticks.major.len() >= 4);
    assert_eq!(m_ticks.major[0].label, "2024-01");
}

#[test]
fn format_tick_avoids_artifacts_and_uses_scientific() {
    assert_eq!(format_tick(-0.0, &ScaleKind::Linear, 0.1), "0");
    assert_eq!(format_tick(-1e-16, &ScaleKind::Linear, 0.1), "0");
    assert_eq!(format_tick(0.1 + 0.2, &ScaleKind::Linear, 0.1), "0.3");
    assert_eq!(format_tick(100_000.0, &ScaleKind::Linear, 25_000.0), "1e5");
    assert_eq!(
        format_tick(250_000.0, &ScaleKind::Linear, 50_000.0),
        "2.5e5"
    );
    assert_eq!(format_tick(0.0005, &ScaleKind::Linear, 0.0001), "5e-4");
    assert_eq!(
        format_tick(-0.00025, &ScaleKind::Linear, 0.00005),
        "-2.5e-4"
    );
    assert_eq!(
        format_tick(0.001, &ScaleKind::Log { base: 10.0 }, 1.0),
        "10⁻³"
    );
    assert_eq!(
        format_tick(10_000.0, &ScaleKind::Log { base: 10.0 }, 1.0),
        "10⁴"
    );
    assert_eq!(
        format_tick(1e-12, &ScaleKind::Log { base: 10.0 }, 1.0),
        "10⁻¹²"
    );
    assert_eq!(format_tick(16.0, &ScaleKind::Log { base: 2.0 }, 1.0), "2⁴");
}

#[test]
fn regression_symlog_subdecade_log_nonpositive_and_extreme_linear_spans() {
    // Symlog sub-decade outside [-linthresh, linthresh] must fall back to >= 2 linear ticks
    let sym_sub = compute_ticks(
        2.0,
        8.0,
        &ScaleKind::Symlog {
            linthresh: 1.0,
            linscale: 1.0,
            base: 10.0,
        },
        5,
    );
    assert!(sym_sub.major.len() >= 2, "got {:?}", sym_sub.major);
    assert!(
        sym_sub
            .major
            .iter()
            .all(|t| t.value >= 2.0 && t.value <= 8.0)
    );

    // Log scale with min <= 0
    let log_neg_pos = compute_ticks(-5.0, 100.0, &ScaleKind::Log { base: 10.0 }, 5);
    assert!(log_neg_pos.major.len() >= 2);
    assert!(log_neg_pos.major.iter().all(|t| t.value > 0.0));

    let log_all_neg = compute_ticks(-10.0, -1.0, &ScaleKind::Log { base: 10.0 }, 5);
    assert!(log_all_neg.major.is_empty());

    // Tiny and huge linear spans
    let tiny = compute_ticks(1e-12, 2e-12, &ScaleKind::Linear, 5);
    assert!(tiny.major.len() >= 2);
    assert!(tiny.major.iter().all(|t| t.value.is_finite()));

    let huge = compute_ticks(1e9, 2e9, &ScaleKind::Linear, 5);
    assert!(huge.major.len() >= 2);
    assert!(huge.major.iter().all(|t| t.value.is_finite()));
}

#[test]
fn logit_power_inverse_and_latitude_ticks() {
    // Logit full core range
    let logit_res = compute_ticks(0.01, 0.99, &ScaleKind::Logit, 6);
    let logit_vals: Vec<f64> = logit_res.major.iter().map(|t| t.value).collect();
    assert_eq!(
        logit_vals,
        vec![0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    );
    assert_eq!(logit_res.major[4].label, "0.5");

    // Logit narrow center fallback
    let logit_narrow = compute_ticks(0.4, 0.48, &ScaleKind::Logit, 5);
    assert!(logit_narrow.major.len() >= 2);

    // Power linear-style nice ticks
    let pow_res = compute_ticks(
        0.0,
        100.0,
        &ScaleKind::Power {
            gamma: 0.5,
            inverse: false,
        },
        6,
    );
    assert_eq!(
        pow_res.major.iter().map(|t| t.value).collect::<Vec<_>>(),
        vec![0.0, 20.0, 40.0, 60.0, 80.0, 100.0]
    );

    // Inverse positive ticks well-spaced in transformed space
    let inv_res = compute_ticks(1.0, 10.0, &ScaleKind::Inverse, 6);
    assert!(inv_res.major.len() >= 4);
    assert!(inv_res.major.iter().all(|t| t.value > 0.0));
    let inv_neg = compute_ticks(-10.0, -1.0, &ScaleKind::Inverse, 5);
    assert!(inv_neg.major.is_empty());

    // SineLat canonical latitude ticks
    let sine_res = compute_ticks(-90.0, 90.0, &ScaleKind::SineLat, 7);
    assert_eq!(
        sine_res.major.iter().map(|t| t.value).collect::<Vec<_>>(),
        vec![-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0]
    );
    assert_eq!(sine_res.major[4].label, "30°");
    assert_eq!(sine_res.major[3].label, "0°");

    // MercatorLat latitude ticks
    let merc_res = compute_ticks(-85.0, 85.0, &ScaleKind::MercatorLat { thresh: 85.0 }, 6);
    assert_eq!(
        merc_res.major.iter().map(|t| t.value).collect::<Vec<_>>(),
        vec![-60.0, -30.0, 0.0, 30.0, 60.0]
    );
    assert_eq!(merc_res.major[0].label, "-60°");
}

#[test]
fn discrete_ticks_zero_aligned_and_sigfig_rounding() {
    // Symmetric contour levels: stride=2 must zero-align so 0 is always included!
    let sym: Vec<f64> = (-5..=5).map(|i| (i as f64) * 0.15).collect();
    let res = compute_discrete_ticks(&sym, 6, &ScaleKind::Linear);
    let vals: Vec<f64> = res.major.iter().map(|t| t.value).collect();
    assert!(
        vals.iter().any(|&v| v.abs() < 1e-12),
        "zero missing: {vals:?}"
    );
    assert_eq!(
        res.major
            .iter()
            .map(|t| t.label.as_str())
            .collect::<Vec<_>>(),
        vec!["-0.6", "-0.3", "0", "0.3", "0.6"]
    );
    assert!(!res.minor.is_empty());

    // SigFigFormatter rounding with base=5 (UltraPlot docstring example)
    assert!((round_sigfig(87.0, 2, 5.0) - 85.0).abs() < 1e-9);
    assert!((round_sigfig(8.7, 2, 5.0) - 8.5).abs() < 1e-9);
    assert!((round_sigfig(-0.0, 3, 1.0)).abs() < 1e-12);

    // Clean step-relative tick formatting without noisy float tails
    assert_eq!(format_tick(0.7175132, &ScaleKind::Linear, 0.28), "0.72");
    assert_eq!(format_tick(0.002, &ScaleKind::Linear, 0.1), "0.002");
}

#[test]
fn exp_cutoff_and_asinh_ticks() {
    let exp_ticks = compute_ticks(
        0.0,
        4.0,
        &ScaleKind::Exp {
            a: 10.0,
            b: 1.0,
            c: 1.0,
            inverse: false,
        },
        5,
    );
    assert!(exp_ticks.major.len() >= 3);

    let exp_inv_ticks = compute_ticks(
        1.0,
        1000.0,
        &ScaleKind::Exp {
            a: 10.0,
            b: 1.0,
            c: 1.0,
            inverse: true,
        },
        5,
    );
    assert!(exp_inv_ticks.major.len() >= 3);

    let cut_ticks = compute_ticks(
        0.0,
        30.0,
        &ScaleKind::Cutoff {
            thresholds: vec![0.0, 10.0, 20.0, 30.0],
            scales: vec![1.0, f64::INFINITY, 1.0],
        },
        6,
    );
    assert!(cut_ticks.major.len() >= 4);
    // No major ticks strictly inside the infinity jump (10, 20)
    assert!(
        cut_ticks
            .major
            .iter()
            .all(|t| t.value <= 10.0 + 1e-9 || t.value >= 20.0 - 1e-9)
    );

    let asinh_ticks = compute_ticks(-100.0, 100.0, &ScaleKind::Asinh { linear_width: 1.0 }, 7);
    assert!(asinh_ticks.major.len() >= 5);
    assert!(asinh_ticks.major.iter().any(|t| t.value == 0.0));

    let logicle_ticks = compute_ticks(-500.0, 262_144.0, &ScaleKind::logicle_default(), 7);
    assert!(logicle_ticks.major.len() >= 4);
    assert!(logicle_ticks.major.iter().any(|t| t.value == 0.0));
    assert!(logicle_ticks.major.iter().any(|t| t.value < 0.0));
    assert!(logicle_ticks.major.iter().any(|t| t.value >= 10_000.0));
}

#[test]
fn locator_and_formatter_specs_live_evaluation_and_serde() {
    let lin = ScaleKind::Linear;

    // Null locator
    let null_res = compute_ticks_with_spec(0.0, 10.0, &lin, 5, Some(&LocatorSpec::Null), None);
    assert!(null_res.major.is_empty());

    // Multiple locator with offset
    let mult_res = compute_ticks_with_spec(
        0.0,
        10.0,
        &lin,
        5,
        Some(&LocatorSpec::Multiple {
            base: 2.5,
            offset: 0.5,
        }),
        None,
    );
    let mult_vals: Vec<f64> = mult_res.major.iter().map(|t| t.value).collect();
    assert_eq!(mult_vals, vec![0.5, 3.0, 5.5, 8.0]);

    // Linear locator (exact numticks)
    let lin_res = compute_ticks_with_spec(
        0.0,
        10.0,
        &lin,
        5,
        Some(&LocatorSpec::Linear { numticks: 5 }),
        None,
    );
    let lin_vals: Vec<f64> = lin_res.major.iter().map(|t| t.value).collect();
    assert_eq!(lin_vals, vec![0.0, 2.5, 5.0, 7.5, 10.0]);

    // Fixed locator + Fixed formatter
    let fixed_res = compute_ticks_with_spec(
        0.0,
        10.0,
        &lin,
        5,
        Some(&LocatorSpec::Fixed(vec![1.0, 4.0, 9.0])),
        Some(&FormatterSpec::Fixed(vec![
            "Low".into(),
            "Mid".into(),
            "High".into(),
        ])),
    );
    assert_eq!(
        fixed_res
            .major
            .iter()
            .map(|t| t.label.as_str())
            .collect::<Vec<_>>(),
        vec!["Low", "Mid", "High"]
    );

    // Discrete locator
    let disc_res = compute_ticks_with_spec(
        0.0,
        10.0,
        &lin,
        5,
        Some(&LocatorSpec::Discrete {
            values: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            nbins: Some(4),
        }),
        None,
    );
    assert!(disc_res.major.len() >= 2);

    // Log locator
    let log_res = compute_ticks_with_spec(
        1.0,
        1000.0,
        &ScaleKind::Log { base: 10.0 },
        5,
        Some(&LocatorSpec::Log { base: 10.0 }),
        None,
    );
    assert_eq!(
        log_res.major.iter().map(|t| t.value).collect::<Vec<_>>(),
        vec![1.0, 10.0, 100.0, 1000.0]
    );

    // Formatters: Auto (untrimmed + prefix/suffix), Null, Simple, Sci, SigFig, Percent, Frac, Degree
    assert_eq!(
        format_tick_with_spec(
            1.0,
            &lin,
            0.5,
            &FormatterSpec::Auto {
                zerotrim: false,
                prefix: "$".into(),
                suffix: "k".into(),
            },
            0
        ),
        "$1.0k"
    );
    assert_eq!(
        format_tick_with_spec(5.0, &lin, 1.0, &FormatterSpec::Null, 0),
        ""
    );
    assert_eq!(
        format_tick_with_spec(
            std::f64::consts::PI,
            &lin,
            0.5,
            &FormatterSpec::Simple {
                precision: Some(2),
                zerotrim: false,
                prefix: "".into(),
                suffix: " m".into(),
            },
            0
        ),
        "3.14 m"
    );
    assert_eq!(
        format_tick_with_spec(1234.0, &lin, 100.0, &FormatterSpec::Sci { precision: 1 }, 0),
        "1.2e3"
    );
    assert_eq!(
        format_tick_with_spec(
            87.0,
            &lin,
            10.0,
            &FormatterSpec::SigFig {
                sigfig: 2,
                base: 5.0,
                zerotrim: true,
            },
            0
        ),
        "85"
    );
    assert_eq!(
        format_tick_with_spec(
            0.25,
            &lin,
            0.25,
            &FormatterSpec::Percent {
                xmax: 1.0,
                decimals: Some(0),
                symbol: "%".into(),
            },
            0
        ),
        "25%"
    );
    assert_eq!(
        format_tick_with_spec(
            std::f64::consts::FRAC_PI_2,
            &lin,
            std::f64::consts::FRAC_PI_2,
            &FormatterSpec::Frac {
                symbol: "π".into(),
                number: std::f64::consts::PI,
            },
            0
        ),
        "π/2"
    );
    assert_eq!(
        format_tick_with_spec(
            -45.0,
            &lin,
            15.0,
            &FormatterSpec::Degree {
                dms: false,
                is_lon: Some(true),
            },
            0
        ),
        "45°W"
    );
    assert_eq!(
        format_tick_with_spec(
            30.5,
            &lin,
            15.0,
            &FormatterSpec::Degree {
                dms: true,
                is_lon: None,
            },
            0
        ),
        "30°30′"
    );

    // Serde defaults round-trip
    let loc_json = r#"{"Log":{}}"#;
    let loc: LocatorSpec = serde_json::from_str(loc_json).unwrap();
    assert_eq!(loc, LocatorSpec::Log { base: 10.0 });

    let fmt_json = r#"{"Percent":{"decimals":null}}"#;
    let fmt: FormatterSpec = serde_json::from_str(fmt_json).unwrap();
    assert_eq!(
        fmt,
        FormatterSpec::Percent {
            xmax: 100.0,
            decimals: None,
            symbol: "%".into(),
        }
    );
}

#[test]
fn maxn_auto_tick_density_matches_ultraplot_steps() {
    // Standard [0, 1] with 6..10 target ticks picks 0.2 step (6 ticks)
    let r01 = compute_ticks(0.0, 1.0, &ScaleKind::Linear, 8);
    assert!((r01.step - 0.2).abs() < 1e-12);
    assert_eq!(r01.major.len(), 6);

    // [0, 2] and [-1, 1] on standard Y-axis density (nbins=9 -> target=10) pick 0.25 step
    let r02 = compute_ticks(0.0, 2.0, &ScaleKind::Linear, 10);
    assert!((r02.step - 0.25).abs() < 1e-12);
    assert_eq!(r02.major.len(), 9);

    let r_sym = compute_ticks(-1.0, 1.0, &ScaleKind::Linear, 10);
    assert!((r_sym.step - 0.25).abs() < 1e-12);
    assert_eq!(r_sym.major.len(), 9);

    // [0, 4] on standard Y-axis density picks 0.5 step
    let r04 = compute_ticks(0.0, 4.0, &ScaleKind::Linear, 10);
    assert!((r04.step - 0.5).abs() < 1e-12);
    assert_eq!(r04.major.len(), 9);

    // Narrow panel (nbins=2 -> target=3) on [0, 1] picks [0, 0.5, 1]
    let r_narrow = compute_ticks(0.0, 1.0, &ScaleKind::Linear, 3);
    assert!((r_narrow.step - 0.5).abs() < 1e-12);
    assert_eq!(
        r_narrow.major.iter().map(|t| t.value).collect::<Vec<_>>(),
        vec![0.0, 0.5, 1.0]
    );

    // Explicit MaxN { nbins: 4 } on [0, 1] picks 0.25 step (5 ticks)
    let r_maxn = compute_ticks_with_spec(
        0.0,
        1.0,
        &ScaleKind::Linear,
        6,
        Some(&LocatorSpec::MaxN { nbins: 4 }),
        None,
    );
    assert!((r_maxn.step - 0.25).abs() < 1e-12);
    assert_eq!(r_maxn.major.len(), 5);
}

#[test]
fn multiple_locator_handles_huge_spans_and_tiny_steps_without_overflow() {
    let cases = [
        (-1e25, 1e25, 1.0, 0.0),
        (-1e308, 1e308, 1.0, 0.0),
        (0.0, 1e10, 1e-12, 0.0),
        (0.0, 1.0, 1e-30, 0.0),
        (1e20, 1e20 + 1e15, 1.0, 0.0),
    ];
    for (lo, hi, base, offset) in cases {
        let res = compute_ticks_with_spec(
            lo,
            hi,
            &ScaleKind::Linear,
            6,
            Some(&LocatorSpec::Multiple { base, offset }),
            None,
        );
        assert!(res.step.is_finite() && res.step > 0.0);
        assert!(res.major.len() <= 1002, "too many ticks for ({lo}, {hi})");
        assert!(res.major.iter().all(|t| t.value.is_finite()));
    }
}

#[test]
fn frac_formatter_zero_and_tiny_values_do_not_emit_zero_symbol() {
    let lin = ScaleKind::Linear;
    let pi_fmt = FormatterSpec::Frac {
        symbol: "π".into(),
        number: std::f64::consts::PI,
    };
    for &v in &[
        0.0,
        -0.0,
        1e-12,
        1e-7 * std::f64::consts::PI,
        -1e-7 * std::f64::consts::PI,
    ] {
        assert_eq!(
            format_tick_with_spec(v, &lin, 1.0, &pi_fmt, 0),
            "0",
            "v={v}"
        );
    }
    assert_eq!(
        format_tick_with_spec(std::f64::consts::PI, &lin, 1.0, &pi_fmt, 0),
        "π"
    );
    assert_eq!(
        format_tick_with_spec(-1.5 * std::f64::consts::PI, &lin, 1.0, &pi_fmt, 0),
        "-3π/2"
    );
}

#[test]
fn datetime_locator_and_formatter_specs_intervals_offsets_and_serde() {
    let t0 = NaiveDate::from_ymd_opt(2024, 1, 1)
        .unwrap()
        .and_hms_opt(0, 0, 0)
        .unwrap()
        .and_utc()
        .timestamp() as f64;
    let t_year = NaiveDate::from_ymd_opt(2025, 1, 1)
        .unwrap()
        .and_hms_opt(0, 0, 0)
        .unwrap()
        .and_utc()
        .timestamp() as f64;
    let t_3yrs = NaiveDate::from_ymd_opt(2027, 1, 1)
        .unwrap()
        .and_hms_opt(0, 0, 0)
        .unwrap()
        .and_utc()
        .timestamp() as f64;

    // Auto DateTime locator with custom count
    let auto_res = compute_ticks_with_spec(
        t0,
        t_year,
        &ScaleKind::DateTime,
        5,
        Some(&LocatorSpec::DateTime {
            interval: None,
            count: Some(6),
        }),
        None,
    );
    assert!(auto_res.major.len() >= 4);
    assert_eq!(auto_res.major[0].label, "2024-01");

    // Explicit fixed intervals: year, month, day, hour, minute, second
    let yr_res = compute_ticks_with_spec(
        t0,
        t_3yrs,
        &ScaleKind::DateTime,
        5,
        Some(&LocatorSpec::DateTime {
            interval: Some("year".into()),
            count: None,
        }),
        None,
    );
    assert_eq!(
        yr_res
            .major
            .iter()
            .map(|t| t.label.as_str())
            .collect::<Vec<_>>(),
        vec!["2024", "2025", "2026", "2027"]
    );

    let mo_res = compute_ticks_with_spec(
        t0,
        t_year,
        &ScaleKind::DateTime,
        4,
        Some(&LocatorSpec::DateTime {
            interval: Some("month".into()),
            count: None,
        }),
        Some(&FormatterSpec::DateTime {
            format: Some("%b %Y".into()),
            tz_offset_secs: 0,
        }),
    );
    assert_eq!(mo_res.major.len(), 13);
    assert_eq!(mo_res.major[0].label, "Jan 2024");
    assert_eq!(mo_res.major[6].label, "Jul 2024");
    assert_eq!(mo_res.major[12].label, "Jan 2025");

    let day_res = compute_ticks_with_spec(
        t0,
        t0 + 4.0 * 86400.0,
        &ScaleKind::Linear,
        3,
        Some(&LocatorSpec::DateTime {
            interval: Some("day".into()),
            count: None,
        }),
        None,
    );
    assert_eq!(day_res.major.len(), 5);
    assert_eq!(day_res.major[0].label, "2024-01-01");
    assert_eq!(day_res.major[4].label, "2024-01-05");

    let hr_res = compute_ticks_with_spec(
        t0,
        t0 + 3.0 * 3600.0,
        &ScaleKind::DateTime,
        2,
        Some(&LocatorSpec::DateTime {
            interval: Some("hour".into()),
            count: None,
        }),
        None,
    );
    assert_eq!(
        hr_res
            .major
            .iter()
            .map(|t| t.label.as_str())
            .collect::<Vec<_>>(),
        vec!["00:00", "01:00", "02:00", "03:00"]
    );

    let min_res = compute_ticks_with_spec(
        t0,
        t0 + 3.0 * 60.0,
        &ScaleKind::DateTime,
        2,
        Some(&LocatorSpec::DateTime {
            interval: Some("minute".into()),
            count: None,
        }),
        None,
    );
    assert_eq!(
        min_res
            .major
            .iter()
            .map(|t| t.label.as_str())
            .collect::<Vec<_>>(),
        vec!["00:00", "00:01", "00:02", "00:03"]
    );

    let sec_res = compute_ticks_with_spec(
        t0,
        t0 + 3.0,
        &ScaleKind::DateTime,
        2,
        Some(&LocatorSpec::DateTime {
            interval: Some("second".into()),
            count: None,
        }),
        None,
    );
    assert_eq!(
        sec_res
            .major
            .iter()
            .map(|t| t.label.as_str())
            .collect::<Vec<_>>(),
        vec!["00:00:00", "00:00:01", "00:00:02", "00:00:03"]
    );

    // FormatterSpec::DateTime with UTC+2, UTC-5, adaptive fallback, and out-of-range offset safety
    assert_eq!(
        format_tick_with_spec(
            t0,
            &ScaleKind::DateTime,
            3600.0,
            &FormatterSpec::DateTime {
                format: Some("%Y-%m-%d %H:%M".into()),
                tz_offset_secs: 7200, // UTC+2
            },
            0
        ),
        "2024-01-01 02:00"
    );
    assert_eq!(
        format_tick_with_spec(
            t0,
            &ScaleKind::DateTime,
            3600.0,
            &FormatterSpec::DateTime {
                format: Some("%Y-%m-%d %H:%M".into()),
                tz_offset_secs: -18000, // UTC-5
            },
            0
        ),
        "2023-12-31 19:00"
    );
    // Adaptive concise fallback with UTC+2
    assert_eq!(
        format_tick_with_spec(
            t0,
            &ScaleKind::DateTime,
            3600.0,
            &FormatterSpec::DateTime {
                format: None,
                tz_offset_secs: 7200,
            },
            0
        ),
        "02:00"
    );
    // Out-of-range timezone offset must fall back cleanly to UTC without panicking
    assert_eq!(
        format_tick_with_spec(
            t0,
            &ScaleKind::DateTime,
            86400.0,
            &FormatterSpec::DateTime {
                format: Some("%Y-%m-%d %H:%M".into()),
                tz_offset_secs: 999_999,
            },
            0
        ),
        "2024-01-01 00:00"
    );

    // Serde defaults roundtrip for LocatorSpec::DateTime and FormatterSpec::DateTime
    let loc_default: LocatorSpec = serde_json::from_str(r#"{"DateTime":{}}"#).unwrap();
    assert_eq!(
        loc_default,
        LocatorSpec::DateTime {
            interval: None,
            count: None,
        }
    );
    let loc_round = LocatorSpec::DateTime {
        interval: Some("month".into()),
        count: Some(8),
    };
    assert_eq!(
        serde_json::from_str::<LocatorSpec>(&serde_json::to_string(&loc_round).unwrap()).unwrap(),
        loc_round
    );

    let fmt_default: FormatterSpec = serde_json::from_str(r#"{"DateTime":{}}"#).unwrap();
    assert_eq!(
        fmt_default,
        FormatterSpec::DateTime {
            format: None,
            tz_offset_secs: 0,
        }
    );
    let fmt_round = FormatterSpec::DateTime {
        format: Some("%b %d".into()),
        tz_offset_secs: -18000,
    };
    assert_eq!(
        serde_json::from_str::<FormatterSpec>(&serde_json::to_string(&fmt_round).unwrap()).unwrap(),
        fmt_round
    );
}
