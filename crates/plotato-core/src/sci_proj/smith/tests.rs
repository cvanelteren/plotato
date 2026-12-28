use super::*;
use crate::sci_proj::test_axes as make_axes;
use plotato_style::{SpineVisibility, Theme};

#[test]
fn passive_impedance_maps_inside_unit_disk() {
    let r_vals = [
        0.0,
        1e-6,
        0.1,
        0.2,
        0.5,
        1.0,
        2.0,
        5.0,
        50.0,
        1e6,
        1e200,
        f64::INFINITY,
    ];
    let x_vals = [
        f64::NEG_INFINITY,
        -1e200,
        -1e6,
        -50.0,
        -5.0,
        -1.0,
        -0.2,
        0.0,
        0.2,
        1.0,
        5.0,
        50.0,
        1e6,
        1e200,
        f64::INFINITY,
    ];

    for &r in &r_vals {
        for &x in &x_vals {
            let [gr, gi] = z_to_gamma(r, x);
            assert!(
                gr.is_finite() && gi.is_finite(),
                "expected finite Gamma for z = {r} + j{x}, got [{gr}, {gi}]"
            );
            let mag = gr.hypot(gi);
            assert!(
                mag <= 1.0 + 1e-12,
                "passive z = {r} + j{x} must satisfy |Gamma| <= 1, got {mag}"
            );
            if r == 0.0 && x.is_finite() {
                assert!(
                    (mag - 1.0).abs() < 1e-12,
                    "purely reactive z = j{x} must lie on unit circle, got |Gamma| = {mag}"
                );
            }
        }
    }

    // Key Smith chart landmarks.
    assert_eq!(z_to_gamma(1.0, 0.0), [0.0, 0.0]);
    assert_eq!(z_to_gamma(0.0, 0.0), [-1.0, 0.0]);
    assert_eq!(z_to_gamma(f64::INFINITY, 0.0), [1.0, 0.0]);
    let [gr_p1, gi_p1] = z_to_gamma(0.0, 1.0);
    assert!(gr_p1.abs() < 1e-15 && (gi_p1 - 1.0).abs() < 1e-15);
    let [gr_m1, gi_m1] = z_to_gamma(0.0, -1.0);
    assert!(gr_m1.abs() < 1e-15 && (gi_m1 + 1.0).abs() < 1e-15);
}

#[test]
fn roundtrip_z_gamma_z_and_singularities() {
    let samples = [
        (0.0, 0.0),
        (0.0, 1.0),
        (0.0, -2.5),
        (0.2, 0.5),
        (0.5, -0.5),
        (1.0, 0.0),
        (1.0, 1.0),
        (2.0, -1.0),
        (5.0, 3.0),
        (10.0, -8.0),
        (-0.5, 0.5),
    ];

    for &(r, x) in &samples {
        let [gr, gi] = z_to_gamma(r, x);
        let [r2, x2] = gamma_to_z(gr, gi)
            .unwrap_or_else(|| panic!("expected finite inverse for z = ({r}, {x})"));
        assert!(
            (r2 - r).abs() < 1e-10 && (x2 - x).abs() < 1e-10,
            "roundtrip mismatch for ({r}, {x}) -> ({gr}, {gi}) -> ({r2}, {x2})"
        );
    }

    // Admittance duality: y = 1 / z maps to the exact same Gamma.
    for &(r, x) in &[(0.5, 0.5), (1.0, 2.0), (2.0, -1.5), (0.2, -0.8)] {
        let denom = r * r + x * x;
        let g = r / denom;
        let b = -x / denom;
        let gz = z_to_gamma(r, x);
        let gy = y_to_gamma(g, b);
        assert!((gz[0] - gy[0]).abs() < 1e-12 && (gz[1] - gy[1]).abs() < 1e-12);
    }

    // Poles and non-finite inputs fail safely without panic.
    assert_eq!(gamma_to_z(1.0, 0.0), None);
    assert_eq!(gamma_to_z(f64::NAN, 0.0), None);
    assert_eq!(gamma_to_z(0.0, f64::INFINITY), None);
    let pole = z_to_gamma(-1.0, 0.0);
    assert!(pole[0].is_nan() && pole[1].is_nan());
    let nan_in = z_to_gamma(f64::NAN, 1.0);
    assert!(nan_in[0].is_nan() && nan_in[1].is_nan());
}

#[test]
fn vswr_values_and_edge_cases() {
    assert!((vswr_from_gamma(0.0, 0.0) - 1.0).abs() < 1e-15);
    assert!((vswr_from_gamma(1.0 / 3.0, 0.0) - 2.0).abs() < 1e-12);
    assert!((vswr_from_gamma(0.0, 0.5) - 3.0).abs() < 1e-12);
    assert!(vswr_from_gamma(1.0, 0.0).is_infinite());
    assert!(vswr_from_gamma(-1.0, 0.0).is_infinite());
    assert!(vswr_from_gamma(0.0, 1.0).is_infinite());
    assert!(vswr_from_gamma(f64::NAN, 0.0).is_nan());
    assert_eq!(gamma_radius_from_vswr(2.0), Some(1.0 / 3.0));
    assert_eq!(gamma_radius_from_vswr(0.5), None);
    assert_eq!(gamma_radius_from_vswr(f64::NAN), None);
}

#[test]
fn apply_smith_grid_emits_unit_circle_arcs_labels_and_hides_spines() {
    let mut ax = make_axes();
    let theme = Theme::ultraplot();
    let cfg = SmithConfig::default();

    apply_smith_grid(&mut ax, &cfg, &theme);

    assert_eq!(ax.config.aspect, Some(1.0));
    assert_eq!(ax.config.xlim, Some((-1.24, 1.24)));
    assert_eq!(ax.config.ylim, Some((-1.24, 1.24)));
    assert_eq!(ax.config.grid_x, Some(false));
    assert_eq!(ax.config.grid_y, Some(false));
    assert_eq!(
        ax.config.spines,
        Some(SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        })
    );

    // 1 real axis + 5 resistance circles + 10 reactance arcs + 1 outer unit circle = 17.
    assert_eq!(ax.series.len(), 17);

    // Every grid vertex must lie within the closed unit disk |Gamma| <= 1.
    for series in &ax.series {
        if let SeriesSpec::Line { x, y, .. } = series {
            assert_eq!(x.len(), y.len());
            for (&gx, &gy) in x.iter().zip(y.iter()) {
                assert!(
                    gx.hypot(gy) <= 1.0 + 1e-9,
                    "grid vertex ({gx}, {gy}) escaped unit disk"
                );
            }
        }
    }

    // Labels: 2 rim endpoints (0, ∞) + 5 resistance + 10 reactance = 17 annotations.
    assert_eq!(ax.annotations.len(), 17);
    for expected in [
        "0", "∞", "0.2", "0.5", "1", "2", "5", "+j0.2", "-j0.2", "+j1", "-j1", "+j5", "-j5",
    ] {
        assert!(
            ax.annotations.iter().any(|a| a.text == expected),
            "missing expected Smith label {expected:?}"
        );
    }
}

#[test]
fn apply_smith_grid_supports_dual_admittance_and_vswr_circles() {
    let mut ax = make_axes();
    let theme = Theme::ultraplot();
    let cfg = SmithConfig {
        admittance_grid: true,
        vswr_circles: vec![1.5, 2.0, 3.0, 0.8, 1.0, f64::NAN, f64::INFINITY],
        ..SmithConfig::default()
    };

    apply_smith_grid(&mut ax, &cfg, &theme);

    // 17 primary + 15 admittance (5 conductance + 10 susceptance) + 3 valid VSWR = 35.
    assert_eq!(ax.series.len(), 35);
    for expected in ["VSWR 1.5", "VSWR 2", "VSWR 3"] {
        assert!(
            ax.annotations.iter().any(|a| a.text == expected),
            "missing expected VSWR label {expected:?}"
        );
    }
    for series in &ax.series {
        if let SeriesSpec::Line { x, y, .. } = series {
            for (&gx, &gy) in x.iter().zip(y.iter()) {
                assert!(gx.hypot(gy) <= 1.0 + 1e-9);
            }
        }
    }
}

#[test]
fn apply_smith_impedance_maps_sweep_markers_and_handles_edge_cases() {
    let mut ax = make_axes();
    let theme = Theme::ultraplot();
    apply_smith_grid(&mut ax, &SmithConfig::default(), &theme);
    let grid_series = ax.series.len();

    let z_real = [25.0, 40.0, 50.0, 75.0, 120.0];
    let z_imag = [-60.0, -20.0, 0.0, 35.0, 90.0];
    let cfg = SmithImpedanceConfig {
        label: Some("S11".to_string()),
        freq_markers: vec![
            SmithFreqMarker::new(2, "2.4 GHz"),
            SmithFreqMarker::new(99, "out-of-bounds"),
        ],
        start_label: Some("1 GHz".to_string()),
        end_label: Some("5 GHz".to_string()),
        ..SmithImpedanceConfig::default()
    };

    let gammas = apply_smith_impedance(&mut ax, &z_real, &z_imag, 50.0, &cfg, &theme)
        .expect("valid impedance sweep");
    assert_eq!(gammas.len(), 5);
    assert!(gammas[2][0].abs() < 1e-15 && gammas[2][1].abs() < 1e-15);
    for &[gr, gi] in &gammas {
        assert!(gr.hypot(gi) <= 1.0 + 1e-12);
    }

    // Added: 1 curve Line + 1 freq_marker Scatter + 1 start Scatter + 1 end Scatter = 4.
    assert_eq!(ax.series.len(), grid_series + 4);
    assert!(ax.annotations.iter().any(|a| a.text == "2.4 GHz"));
    assert!(ax.annotations.iter().any(|a| a.text == "1 GHz"));
    assert!(ax.annotations.iter().any(|a| a.text == "5 GHz"));
    assert!(!ax.annotations.iter().any(|a| a.text == "out-of-bounds"));

    // NaN splitting creates two segments with deduplicated legend label.
    let mut ax_nan = make_axes();
    let nan_cfg = SmithImpedanceConfig {
        label: Some("Gap trace".to_string()),
        show_start_marker: false,
        show_end_marker: false,
        ..SmithImpedanceConfig::default()
    };
    let g_nan = apply_smith_impedance(
        &mut ax_nan,
        &[50.0, 75.0, f64::NAN, 25.0, 30.0],
        &[0.0, 25.0, 10.0, -25.0, -10.0],
        50.0,
        &nan_cfg,
        &theme,
    )
    .expect("NaN-safe sweep");
    assert!(g_nan[2][0].is_nan() && g_nan[2][1].is_nan());
    assert_eq!(ax_nan.series.len(), 2);
    let labeled_count = ax_nan
        .series
        .iter()
        .filter(|s| matches!(s, SeriesSpec::Line { label: Some(_), .. }))
        .count();
    assert_eq!(labeled_count, 1);

    // Graceful error handling on invalid inputs.
    assert!(
        apply_smith_impedance(&mut ax_nan, &[50.0], &[0.0, 1.0], 50.0, &nan_cfg, &theme).is_err()
    );
    assert!(apply_smith_impedance(&mut ax_nan, &[50.0], &[0.0], 0.0, &nan_cfg, &theme).is_err());
    assert!(
        apply_smith_impedance(&mut ax_nan, &[50.0], &[0.0], f64::NAN, &nan_cfg, &theme).is_err()
    );
    assert!(
        apply_smith_impedance(&mut ax_nan, &[], &[], 50.0, &nan_cfg, &theme)
            .expect("empty slice ok")
            .is_empty()
    );
}

#[test]
fn single_point_and_isolated_interior_runs_preserve_labels_and_points() {
    let theme = Theme::ultraplot();

    // 1. Single-point trace with default start/end markers keeps its legend label.
    let mut ax_single = make_axes();
    let cfg_single = SmithImpedanceConfig {
        label: Some("Single".to_string()),
        ..SmithImpedanceConfig::default()
    };
    apply_smith_impedance(&mut ax_single, &[75.0], &[25.0], 50.0, &cfg_single, &theme)
        .expect("single point ok");
    let single_labeled = ax_single
        .series
        .iter()
        .filter(|s| matches!(s, SeriesSpec::Scatter { label: Some(l), .. } if l == "Single"))
        .count();
    assert_eq!(single_labeled, 1);

    // 2. Trace starting with [valid, NaN, valid, valid] preserves its legend label on the line.
    let mut ax_lead = make_axes();
    let cfg_lead = SmithImpedanceConfig {
        label: Some("Lead".to_string()),
        ..SmithImpedanceConfig::default()
    };
    apply_smith_impedance(
        &mut ax_lead,
        &[50.0, f64::NAN, 75.0, 100.0],
        &[0.0, 0.0, 25.0, 50.0],
        50.0,
        &cfg_lead,
        &theme,
    )
    .expect("leading single ok");
    let lead_labeled = ax_lead
        .series
        .iter()
        .filter(|s| {
            matches!(
                s,
                SeriesSpec::Line { label: Some(l), .. }
                    | SeriesSpec::Scatter { label: Some(l), .. }
                    if l == "Lead"
            )
        })
        .count();
    assert_eq!(lead_labeled, 1);

    // 3. Isolated interior single-point run [v0, v1, NaN, v2, NaN, v3, v4] is emitted as Scatter.
    let mut ax_mid = make_axes();
    let cfg_mid = SmithImpedanceConfig {
        label: Some("Mid".to_string()),
        show_start_marker: true,
        show_end_marker: true,
        ..SmithImpedanceConfig::default()
    };
    apply_smith_impedance(
        &mut ax_mid,
        &[25.0, 40.0, f64::NAN, 50.0, f64::NAN, 80.0, 120.0],
        &[-20.0, -10.0, 0.0, 0.0, 0.0, 20.0, 40.0],
        50.0,
        &cfg_mid,
        &theme,
    )
    .expect("interior single ok");
    // Expect: 2 Line runs + 1 interior Scatter (at (0, 0)) + 1 start Scatter + 1 end Scatter = 5.
    assert_eq!(ax_mid.series.len(), 5);
    assert!(ax_mid.series.iter().any(|s| {
        matches!(
            s,
            SeriesSpec::Scatter { x, y, .. }
                if x.len() == 1 && x[0].abs() < 1e-12 && y[0].abs() < 1e-12
        )
    }));
}

#[test]
fn sample_reactance_arc_small_x_stays_in_unit_disk_and_smooth() {
    for &x in &[1.1e-12_f64, -1.1e-12, 1e-10, -1e-9, 1e-8, 1e-5] {
        let (xs, ys) = sample_reactance_arc(x, 160, false);
        assert!(xs.len() >= 25);
        // Starts at exact open-circuit point (1, 0).
        assert!((xs[0] - 1.0).abs() < 1e-15 && ys[0].abs() < 1e-15);
        // Ends at exact rim point z_to_gamma(0, x).
        let [gx_end, gy_end] = z_to_gamma(0.0, x);
        assert!((xs[xs.len() - 1] - gx_end).abs() < 1e-12);
        assert!((ys[ys.len() - 1] - gy_end).abs() < 1e-12);

        let mut prev_abs_y = -1.0_f64;
        for (&gx, &gy) in xs.iter().zip(ys.iter()) {
            assert!(
                gx.hypot(gy) <= 1.0 + 1e-15,
                "small reactance x={x} escaped unit disk at ({gx}, {gy})"
            );
            if gy != 0.0 {
                assert_eq!(gy.signum(), x.signum());
            }
            assert!(
                gy.abs() >= prev_abs_y - 1e-30,
                "staircase jitter detected in gy for x={x}"
            );
            prev_abs_y = gy.abs();
        }
    }
}

#[test]
fn gamma_to_z_scaling_near_pole_and_vswr_overflow() {
    // Large finite |Gamma| returns finite Mobius limit [-1, 0] instead of None.
    let z_big = gamma_to_z(1e200, 0.0).expect("large |Gamma| should scale");
    assert!((z_big[0] + 1.0).abs() < 1e-12 && z_big[1].abs() < 1e-12);
    let z_huge = gamma_to_z(1e308, 1e308).expect("huge |Gamma| should scale");
    assert!((z_huge[0] + 1.0).abs() < 1e-12 && z_huge[1].is_finite());

    // High impedance near open-circuit pole (1 - gr ~ 6.66e-16) still round-trips.
    let [gr, gi] = z_to_gamma(3e15, 0.0);
    let z_hi = gamma_to_z(gr, gi).expect("high impedance z=3e15 must invert");
    assert!(z_hi[0] > 1e15 && z_hi[1].abs() < 1e-12);

    // Overflowing hypot for finite active reflection returns +inf (not NaN).
    assert!(vswr_from_gamma(1e308, 1e308).is_infinite());
    assert!(vswr_from_gamma(1e308, 1e308).is_sign_positive());
}

#[test]
fn nan_alpha_sanitized_and_cycle_colors_track_logical_traces() {
    let mut ax = make_axes();
    let theme = Theme::ultraplot();
    let grid_cfg = SmithConfig {
        admittance_grid: true,
        vswr_circles: vec![2.0],
        grid_alpha: f32::NAN,
        admittance_alpha: f32::NAN,
        vswr_alpha: f32::NAN,
        ..SmithConfig::default()
    };
    apply_smith_grid(&mut ax, &grid_cfg, &theme);

    // Trace 0: NaN-split 2-segment trace with NaN alpha and low custom zorder (< 12).
    let cfg0 = SmithImpedanceConfig {
        alpha: f32::NAN,
        zorder: Some(8),
        ..SmithImpedanceConfig::default()
    };
    apply_smith_impedance(
        &mut ax,
        &[25.0, 50.0, f64::NAN, 75.0, 100.0],
        &[-20.0, 0.0, 0.0, 20.0, 40.0],
        50.0,
        &cfg0,
        &theme,
    )
    .unwrap();

    // Trace 1: single-point Scatter-only trace.
    apply_smith_impedance(
        &mut ax,
        &[60.0],
        &[15.0],
        50.0,
        &SmithImpedanceConfig::default(),
        &theme,
    )
    .unwrap();

    // Trace 2: standard trace.
    apply_smith_impedance(
        &mut ax,
        &[40.0, 80.0],
        &[10.0, -10.0],
        50.0,
        &SmithImpedanceConfig::default(),
        &theme,
    )
    .unwrap();

    // No NaN alpha anywhere.
    for s in &ax.series {
        match s {
            SeriesSpec::Line { alpha, .. } | SeriesSpec::Scatter { alpha, .. } => {
                assert!(alpha.is_finite(), "NaN alpha leaked into series");
            }
            _ => {}
        }
    }
    assert!(ax.validate().is_ok());

    // Verify trace 0, trace 1, trace 2 received cycle colors 0, 1, 2 respectively.
    let c0 = theme.cycle.color_at(0);
    let c1 = theme.cycle.color_at(1);
    let c2 = theme.cycle.color_at(2);
    let data_series: Vec<&SeriesSpec> = ax
        .series
        .iter()
        .filter(|s| {
            !matches!(
                s,
                SeriesSpec::Line {
                    label: None,
                    markersize,
                    zorder,
                    ..
                } if *markersize == 0.0 && *zorder <= 5
            )
        })
        .collect();
    // Trace 0 first line -> c0
    assert!(matches!(data_series[0], SeriesSpec::Line { color, .. } if *color == c0));
    // Trace 1 single-point start marker -> edgecolor == Some(c1)
    let trace1_found = data_series
        .iter()
        .any(|s| matches!(s, SeriesSpec::Scatter { edgecolor: Some(ec), .. } if *ec == c1));
    assert!(trace1_found, "single-point trace should get cycle color 1");
    // Trace 2 line -> c2
    let trace2_found = data_series
        .iter()
        .any(|s| matches!(s, SeriesSpec::Line { color, .. } if *color == c2));
    assert!(trace2_found, "third trace should get cycle color 2");
}
