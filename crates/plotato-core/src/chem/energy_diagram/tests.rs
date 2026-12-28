use super::label_avoidance::{LevelBarBox, PlacedBox, estimate_box_size, make_aligned_box};
use super::*;
use crate::CoreError;
use crate::chem::test_axes;
use crate::spec::{PatchSpec, SeriesSpec};
use plotato_style::{Color, LineStyle, SpineVisibility, TextVAlign, Theme};

#[test]
fn single_pathway_levels_connectors_labels_and_clean_axes() {
    let mut ax = test_axes();
    let theme = Theme::ultraplot();
    let pathway = EnergyPathway::new(vec![
        EnergyState::new("R", 0.0).with_sublabel("Reactant"),
        EnergyState::transition_state("TS1", 18.4),
        EnergyState::new("P", -12.6).with_sublabel("Product"),
    ]);
    let cfg = EnergyDiagramConfig::default();

    apply_energy_diagram(&mut ax, &[pathway], &cfg, &theme).unwrap();
    assert!(ax.validate().is_ok());

    // 2 dashed connectors + 3 thick horizontal level bars = 5 Line series.
    assert_eq!(ax.series.len(), 5);

    let level_bars: Vec<_> = ax
        .series
        .iter()
        .filter(|s| {
            matches!(
                s,
                SeriesSpec::Line {
                    linewidth,
                    linestyle: LineStyle::Solid,
                    ..
                } if (*linewidth - cfg.level_linewidth).abs() < 1e-12
            )
        })
        .collect();
    assert_eq!(level_bars.len(), 3);

    let connectors: Vec<_> = ax
        .series
        .iter()
        .filter(|s| {
            matches!(
                s,
                SeriesSpec::Line {
                    linestyle: LineStyle::Dashed,
                    ..
                }
            )
        })
        .collect();
    assert_eq!(connectors.len(), 2);

    // Verify exact level coordinates and horizontal bar width.
    let expected_energies = [0.0, 18.4, -12.6];
    for (idx, (bar, &expected_e)) in level_bars.iter().zip(expected_energies.iter()).enumerate() {
        match bar {
            SeriesSpec::Line { x, y, .. } => {
                assert_eq!(x.len(), 2);
                assert_eq!(y.len(), 2);
                assert!((y[0] - expected_e).abs() < 1e-12);
                assert!((y[1] - expected_e).abs() < 1e-12);
                assert!(((x[1] - x[0]) - cfg.level_width).abs() < 1e-12);
                assert!((0.5 * (x[0] + x[1]) - idx as f64).abs() < 1e-12);
            }
            other => panic!("expected Line series for level bar, got {other:?}"),
        }
    }

    // Verify energy values and state labels (including TS dagger and sublabel).
    let texts: Vec<&str> = ax.annotations.iter().map(|a| a.text.as_str()).collect();
    assert!(texts.contains(&"0.0"));
    assert!(texts.contains(&"18.4"));
    assert!(texts.contains(&"-12.6"));
    assert!(texts.contains(&r"TS1$^\ddagger$"));
    assert!(texts.contains(&"R\nReactant"));
    assert!(texts.contains(&"P\nProduct"));

    // Verify clean left/bottom spines, hidden x-ticks, and Plotato math axis labels.
    assert_eq!(
        ax.config.spines,
        Some(SpineVisibility {
            left: true,
            right: false,
            top: false,
            bottom: true,
        })
    );
    assert_eq!(ax.config.xticks, Some(Vec::new()));
    assert_eq!(ax.config.xticklabels, Some(Vec::new()));
    assert_eq!(ax.config.xlabel.as_deref(), Some("Reaction coordinate"));
    assert_eq!(
        ax.config.ylabel.as_deref(),
        Some(r"Relative free energy ($\Delta G$, kcal/mol)")
    );

    // Ensure no circular/middle dots anywhere in emitted text.
    for ann in &ax.annotations {
        assert!(!ann.text.contains('·'));
        assert!(!ann.text.contains('•'));
        assert!(!ann.text.contains('●'));
    }
}

#[test]
fn catalytic_vs_uncatalyzed_multi_pathway_overlay_and_collision_avoidance() {
    let mut ax = test_axes();
    let theme = Theme::ultraplot();

    let uncatalyzed = EnergyPathway::new(vec![
        EnergyState::new("R", 0.0).with_position(0.0),
        EnergyState::transition_state("TS (uncat.)", 24.5).with_position(1.5),
        EnergyState::new("P", -10.0).with_position(3.0),
    ])
    .with_name("Uncatalyzed")
    .with_linestyle(LineStyle::Dashed);

    let catalyzed = EnergyPathway::new(vec![
        EnergyState::new("R", 0.0).with_position(0.0),
        EnergyState::transition_state("TS1", 11.2).with_position(1.0),
        EnergyState::new("Int", -2.4).with_position(1.5),
        EnergyState::transition_state("TS2", 9.8).with_position(2.0),
        EnergyState::new("P", -10.0).with_position(3.0),
    ])
    .with_name("Catalyzed")
    .with_linestyle(LineStyle::Solid);

    let cfg = EnergyDiagramConfig {
        connector_style: ConnectorStyle::Smooth,
        ..Default::default()
    };

    apply_energy_diagram(&mut ax, &[uncatalyzed, catalyzed], &cfg, &theme).unwrap();
    assert!(ax.validate().is_ok());

    // Legend labels appear exactly once per pathway with distinct automatic cycle colors.
    let labeled: Vec<(&str, Color)> = ax
        .series
        .iter()
        .filter_map(|s| match s {
            SeriesSpec::Line {
                label: Some(lbl),
                color,
                ..
            } => Some((lbl.as_str(), *color)),
            _ => None,
        })
        .collect();
    assert_eq!(labeled.len(), 2);
    assert_eq!(labeled[0].0, "Uncatalyzed");
    assert_eq!(labeled[1].0, "Catalyzed");
    assert_ne!(labeled[0].1, labeled[1].1);

    // Shared R (0.0) and P (-10.0) labels/values are deduplicated rather than drawn twice.
    let r_count = ax.annotations.iter().filter(|a| a.text == "R").count();
    let zero_count = ax.annotations.iter().filter(|a| a.text == "0.0").count();
    let p_count = ax.annotations.iter().filter(|a| a.text == "P").count();
    assert_eq!(r_count, 1);
    assert_eq!(zero_count, 1);
    assert_eq!(p_count, 1);

    // Now test tightly overlapping pathways at the exact same x and nearly identical energy
    // to verify collision-avoidant vertical offset kicks in.
    let mut ax_overlap = test_axes();
    let pw_a = EnergyPathway::new(vec![
        EnergyState::new("R", 0.0).with_position(0.0),
        EnergyState::transition_state("TS-A", 15.2).with_position(1.0),
        EnergyState::new("P", -4.0).with_position(2.0),
    ]);
    let pw_b = EnergyPathway::new(vec![
        EnergyState::new("R", 0.0).with_position(0.0),
        EnergyState::transition_state("TS-B", 14.9).with_position(1.0),
        EnergyState::new("P", -4.0).with_position(2.0),
    ]);

    apply_energy_diagram(
        &mut ax_overlap,
        &[pw_a, pw_b],
        &EnergyDiagramConfig::default(),
        &theme,
    )
    .unwrap();
    assert!(ax_overlap.validate().is_ok());

    let val_a = ax_overlap
        .annotations
        .iter()
        .find(|a| a.text == "15.2")
        .expect("15.2 value annotation present");
    let val_b = ax_overlap
        .annotations
        .iter()
        .find(|a| a.text == "14.9")
        .expect("14.9 value annotation present");
    // Collision avoidance separates the two value annotations vertically far more than
    // their raw 0.3 kcal/mol difference (e.g., flipping the lower one below its bar).
    assert!(
        (val_a.y - val_b.y).abs() > 0.8,
        "expected collision-avoidant vertical separation, got val_a.y={} vs val_b.y={}",
        val_a.y,
        val_b.y
    );
}

#[test]
fn smooth_hermite_connectors_have_zero_endpoint_slope_and_no_overshoot() {
    let (xs, ys) = hermite_connector(0.21, 0.0, 0.79, 20.0, 41);
    assert_eq!(xs.len(), 41);
    assert_eq!(ys.len(), 41);

    // Exact endpoints and midpoint symmetry.
    assert!((xs[0] - 0.21).abs() < 1e-12);
    assert!((ys[0] - 0.0).abs() < 1e-12);
    assert!((xs[40] - 0.79).abs() < 1e-12);
    assert!((ys[40] - 20.0).abs() < 1e-12);
    assert!((ys[20] - 10.0).abs() < 1e-12);

    // Zero slope at both endpoints: secant slope over first/last step is tiny relative to
    // overall chord slope.
    let chord_slope: f64 = (20.0 - 0.0) / (0.79 - 0.21);
    let start_slope = (ys[1] - ys[0]) / (xs[1] - xs[0]);
    let end_slope = (ys[40] - ys[39]) / (xs[40] - xs[39]);
    assert!(start_slope.abs() < 0.08 * chord_slope.abs());
    assert!(end_slope.abs() < 0.08 * chord_slope.abs());

    // Strict monotonicity without overshoot.
    for w in ys.windows(2) {
        assert!(w[1] >= w[0] - 1e-12);
        assert!(w[0] >= -1e-12 && w[1] <= 20.0 + 1e-12);
    }

    // Integration check through apply_energy_diagram with ConnectorStyle::Smooth.
    let mut ax = test_axes();
    let theme = Theme::ultraplot();
    let pw = EnergyPathway::new(vec![
        EnergyState::new("R", 0.0),
        EnergyState::transition_state("TS", 22.0),
        EnergyState::new("P", -6.0),
    ]);
    let cfg = EnergyDiagramConfig {
        connector_style: ConnectorStyle::Smooth,
        smooth_samples: 28,
        ..Default::default()
    };
    apply_energy_diagram(&mut ax, &[pw], &cfg, &theme).unwrap();
    assert!(ax.validate().is_ok());

    let smooth_curves: Vec<_> = ax
        .series
        .iter()
        .filter(|s| matches!(s, SeriesSpec::Line { x, .. } if x.len() == 28))
        .collect();
    assert_eq!(smooth_curves.len(), 2);
    match smooth_curves[0] {
        SeriesSpec::Line { x, y, .. } => {
            let hw = 0.5 * cfg.level_width;
            assert!((x[0] - hw).abs() < 1e-12);
            assert!((x[27] - (1.0 - hw)).abs() < 1e-12);
            assert!((y[0] - 0.0).abs() < 1e-12);
            assert!((y[27] - 22.0).abs() < 1e-12);
        }
        _ => unreachable!(),
    }
}

#[test]
fn delta_g_dagger_and_reaction_energy_brackets() {
    let mut ax = test_axes();
    let theme = Theme::ultraplot();
    let pw = EnergyPathway::new(vec![
        EnergyState::new("R", 0.0),
        EnergyState::transition_state("TS", 18.4),
        EnergyState::new("P", -12.6),
    ]);
    let cfg = EnergyDiagramConfig {
        brackets: vec![
            // Auto-formatted activation barrier bracket (DeltaG‡ = 18.4 kcal/mol)
            EnergyBracket::new(0, 1).with_pathway(0),
            // Custom reaction enthalpy bracket shifted right of P
            EnergyBracket::new(0, 2)
                .with_pathway(0)
                .with_label(r"$\Delta H$ = -12.6 kcal/mol")
                .with_x_offset(0.35),
        ],
        ..Default::default()
    };

    apply_energy_diagram(&mut ax, &[pw], &cfg, &theme).unwrap();
    assert!(ax.validate().is_ok());

    // Each bracket emits two PatchSpec::Arrow heads meeting at y_mid (total = 4).
    let arrows: Vec<_> = ax
        .patches
        .iter()
        .filter(|p| matches!(p, PatchSpec::Arrow { .. }))
        .collect();
    assert_eq!(arrows.len(), 4);

    // Verify the DeltaG‡ bracket arrows span [0.0, 18.4] at x = 1.0 with midpoint 9.2.
    match (&arrows[0], &arrows[1]) {
        (
            PatchSpec::Arrow {
                x: x1,
                y: y1,
                xytext: t1,
                ..
            },
            PatchSpec::Arrow {
                x: x2,
                y: y2,
                xytext: t2,
                ..
            },
        ) => {
            assert!((*x1 - 1.0).abs() < 1e-12);
            assert!((*x2 - 1.0).abs() < 1e-12);
            assert!((*y1 - 18.4).abs() < 1e-12);
            assert!((*y2 - 0.0).abs() < 1e-12);
            assert!((t1[1] - 9.2).abs() < 1e-12);
            assert!((t2[1] - 9.2).abs() < 1e-12);
        }
        _ => panic!("expected vertical double-headed arrow pair"),
    }

    // Verify auto-generated DeltaG‡ label and custom DeltaH label exist.
    assert!(
        ax.annotations
            .iter()
            .any(|a| a.text == r"$\Delta G^\ddagger$ = 18.4 kcal/mol")
    );
    assert!(
        ax.annotations
            .iter()
            .any(|a| a.text == r"$\Delta H$ = -12.6 kcal/mol")
    );
}

#[test]
fn handles_empty_nonfinite_and_invalid_inputs_gracefully() {
    let theme = Theme::ultraplot();

    // Empty pathways -> Ok(()) without panic.
    let mut ax_empty = test_axes();
    apply_energy_diagram(&mut ax_empty, &[], &EnergyDiagramConfig::default(), &theme).unwrap();
    assert!(ax_empty.series.is_empty());

    // NaN / Inf states are skipped cleanly without emitting invalid coordinates.
    let mut ax_nan = test_axes();
    let pw_nan = EnergyPathway::new(vec![
        EnergyState::new("R", -1e-9),
        EnergyState::new("BadE", f64::NAN),
        EnergyState::new("BadPos", 5.0).with_position(f64::INFINITY),
        EnergyState::new("P", -8.0).with_position(1.0),
    ]);
    apply_energy_diagram(
        &mut ax_nan,
        &[pw_nan],
        &EnergyDiagramConfig::default(),
        &theme,
    )
    .unwrap();
    assert!(ax_nan.validate().is_ok());
    // -1e-9 normalizes cleanly to "0.0", never "-0.0".
    assert!(ax_nan.annotations.iter().any(|a| a.text == "0.0"));
    assert!(!ax_nan.annotations.iter().any(|a| a.text == "-0.0"));

    // Invalid config parameters return Err(CoreError::InvalidSpec).
    let mut ax_bad = test_axes();
    let bad_cfg = EnergyDiagramConfig {
        level_width: -0.5,
        ..Default::default()
    };
    assert!(matches!(
        apply_energy_diagram(&mut ax_bad, &[], &bad_cfg, &theme),
        Err(CoreError::InvalidSpec(_))
    ));

    // Out-of-bounds bracket index returns Err(CoreError::InvalidSpec).
    let mut ax_bad_br = test_axes();
    let pw_small = EnergyPathway::new(vec![EnergyState::new("R", 0.0)]);
    let bad_br_cfg = EnergyDiagramConfig {
        brackets: vec![EnergyBracket::new(0, 5)],
        ..Default::default()
    };
    assert!(matches!(
        apply_energy_diagram(&mut ax_bad_br, &[pw_small], &bad_br_cfg, &theme),
        Err(CoreError::InvalidSpec(_))
    ));

    // ConnectorStyle parsing and serde round-trip.
    assert_eq!(
        ConnectorStyle::from_name("hermite").unwrap(),
        ConnectorStyle::Smooth
    );
    assert_eq!(
        ConnectorStyle::from_name("--").unwrap(),
        ConnectorStyle::Dashed
    );
    assert_eq!(
        ConnectorStyle::from_name("solid").unwrap(),
        ConnectorStyle::Solid
    );
    assert!(ConnectorStyle::from_name("zigzag").is_err());

    let json = serde_json::to_string(&EnergyDiagramConfig::default()).unwrap();
    let decoded: EnergyDiagramConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, EnergyDiagramConfig::default());
}

#[test]
fn small_energy_scales_and_isoenergetic_diagrams_scale_proportionally() {
    let theme = Theme::ultraplot();

    // Hartree scale (~0.06 Ha total span) must not inflate to hardcoded 10.0 spans.
    let mut ax_ha = test_axes();
    let pw_ha = EnergyPathway::new(vec![
        EnergyState::new("R", 0.0),
        EnergyState::transition_state("TS", 0.045),
        EnergyState::new("P", -0.015),
    ]);
    let cfg_ha = EnergyDiagramConfig {
        units: Some("Ha".to_string()),
        value_decimals: 3,
        ..Default::default()
    };
    apply_energy_diagram(&mut ax_ha, &[pw_ha], &cfg_ha, &theme).unwrap();
    assert!(ax_ha.validate().is_ok());

    let (ylo_ha, yhi_ha) = ax_ha.config.ylim.expect("ylim computed for Hartree scale");
    assert!(
        (yhi_ha - ylo_ha) < 0.20,
        "Hartree ylim span should stay proportional to 0.06 Ha, got ({ylo_ha}, {yhi_ha})"
    );
    let ts_val = ax_ha
        .annotations
        .iter()
        .find(|a| a.text == "0.045")
        .expect("TS energy annotation present");
    assert!(
        (ts_val.y - 0.045).abs() < 0.01,
        "Hartree value offset should be proportional to 0.06 Ha, got {}",
        ts_val.y - 0.045
    );

    // eV scale (~1.6 eV span) must frame tightly without 10.0 inflation.
    let mut ax_ev = test_axes();
    let pw_ev = EnergyPathway::new(vec![
        EnergyState::new("R", 0.0),
        EnergyState::transition_state("TS", 1.2),
        EnergyState::new("P", -0.4),
    ]);
    let cfg_ev = EnergyDiagramConfig {
        units: Some("eV".to_string()),
        value_decimals: 2,
        ..Default::default()
    };
    apply_energy_diagram(&mut ax_ev, &[pw_ev], &cfg_ev, &theme).unwrap();
    assert!(ax_ev.validate().is_ok());
    let (ylo_ev, yhi_ev) = ax_ev.config.ylim.expect("ylim computed for eV scale");
    assert!(
        (yhi_ev - ylo_ev) < 3.5,
        "eV ylim span should stay proportional to 1.6 eV, got ({ylo_ev}, {yhi_ev})"
    );

    // Truly isoenergetic single-energy diagram remains finite and well-framed.
    let mut ax_iso = test_axes();
    let pw_iso = EnergyPathway::new(vec![EnergyState::new("A", 2.5), EnergyState::new("B", 2.5)]);
    apply_energy_diagram(
        &mut ax_iso,
        &[pw_iso],
        &EnergyDiagramConfig::default(),
        &theme,
    )
    .unwrap();
    assert!(ax_iso.validate().is_ok());
    let (ylo_iso, yhi_iso) = ax_iso.config.ylim.expect("ylim computed for isoenergetic");
    assert!(ylo_iso.is_finite() && yhi_iso.is_finite() && yhi_iso > ylo_iso);
    assert!(ylo_iso < 2.5 && yhi_iso > 2.5);
}

#[test]
fn touching_overlapping_same_x_connectors_and_hermite_validation() {
    let theme = Theme::ultraplot();

    // Direct hermite_connector checks: minimum sample enforcement and non-finite handling.
    let (xs_min, ys_min) = hermite_connector(0.0, 0.0, 1.0, 10.0, 2);
    assert_eq!(xs_min.len(), 4);
    assert_eq!(ys_min.len(), 4);
    let chord = 10.0;
    let first_slope = (ys_min[1] - ys_min[0]) / (xs_min[1] - xs_min[0]);
    assert!(
        first_slope < chord,
        "enforced n_samples >= 4 must exhibit S-curve curvature, got first_slope={first_slope}"
    );

    let (xs_nan, ys_nan) = hermite_connector(0.0, f64::NAN, 1.0, 10.0, 16);
    assert!(xs_nan.is_empty() && ys_nan.is_empty());

    let (xs_vert, ys_vert) = hermite_connector(1.0, 0.0, 1.0, 10.0, 32);
    assert_eq!(xs_vert, vec![1.0, 1.0]);
    assert_eq!(ys_vert, vec![0.0, 10.0]);

    // validate_config rejects smooth_samples < 4 and non-finite connector_alpha.
    for bad_samples in [0, 1, 2, 3] {
        let mut ax_bad = test_axes();
        let bad_cfg = EnergyDiagramConfig {
            connector_style: ConnectorStyle::Smooth,
            smooth_samples: bad_samples,
            ..Default::default()
        };
        assert!(matches!(
            apply_energy_diagram(&mut ax_bad, &[], &bad_cfg, &theme),
            Err(CoreError::InvalidSpec(_))
        ));
    }
    let mut ax_nan_alpha = test_axes();
    let bad_alpha_cfg = EnergyDiagramConfig {
        connector_alpha: f32::NAN,
        ..Default::default()
    };
    assert!(matches!(
        apply_energy_diagram(&mut ax_nan_alpha, &[], &bad_alpha_cfg, &theme),
        Err(CoreError::InvalidSpec(_))
    ));

    // 1. Edge-to-edge touching bars (level_width = 0.5, x = 0.0 and x = 0.5):
    //    connect vertically at touching edge x = 0.25 without cutting across either bar.
    let mut ax_touch = test_axes();
    let pw_touch = EnergyPathway::new(vec![
        EnergyState::new("A", 0.0).with_position(0.0),
        EnergyState::new("B", 10.0).with_position(0.5),
    ]);
    let cfg_touch = EnergyDiagramConfig {
        connector_style: ConnectorStyle::Smooth,
        level_width: 0.5,
        ..Default::default()
    };
    apply_energy_diagram(&mut ax_touch, &[pw_touch], &cfg_touch, &theme).unwrap();
    assert!(ax_touch.validate().is_ok());
    let touch_conn: Vec<_> = ax_touch
        .series
        .iter()
        .filter(|s| {
            matches!(
                s,
                SeriesSpec::Line { linewidth, .. }
                    if (*linewidth - cfg_touch.connector_linewidth).abs() < 1e-12
            )
        })
        .collect();
    assert_eq!(touch_conn.len(), 1);
    match touch_conn[0] {
        SeriesSpec::Line { x, y, .. } => {
            assert_eq!(x.len(), 2);
            assert!((x[0] - 0.25).abs() < 1e-12);
            assert!((x[1] - 0.25).abs() < 1e-12);
            assert!((y[0] - 0.0).abs() < 1e-12);
            assert!((y[1] - 10.0).abs() < 1e-12);
        }
        _ => unreachable!(),
    }

    // 2. Overlapping bars (level_width = 0.6, x = 0.0 and x = 0.3) and same-x bars (x = 0.3):
    //    connect vertically at overlap midpoint x = 0.15 and at shared x = 0.3.
    let mut ax_ov = test_axes();
    let pw_ov = EnergyPathway::new(vec![
        EnergyState::new("A", 0.0).with_position(0.0),
        EnergyState::new("B", 10.0).with_position(0.3),
        EnergyState::new("C", 18.0).with_position(0.3),
        EnergyState::new("D", 18.0).with_position(0.3),
    ]);
    let cfg_ov = EnergyDiagramConfig {
        connector_style: ConnectorStyle::Smooth,
        level_width: 0.6,
        ..Default::default()
    };
    apply_energy_diagram(&mut ax_ov, &[pw_ov], &cfg_ov, &theme).unwrap();
    assert!(ax_ov.validate().is_ok());
    let ov_conns: Vec<_> = ax_ov
        .series
        .iter()
        .filter(|s| {
            matches!(
                s,
                SeriesSpec::Line { linewidth, .. }
                    if (*linewidth - cfg_ov.connector_linewidth).abs() < 1e-12
            )
        })
        .collect();
    // C -> D has identical (x, y) so its zero-length connector is omitted (2 connectors emitted).
    assert_eq!(ov_conns.len(), 2);
    match ov_conns[0] {
        SeriesSpec::Line { x, y, .. } => {
            assert_eq!(x.len(), 2);
            assert!((x[0] - 0.15).abs() < 1e-12 && (x[1] - 0.15).abs() < 1e-12);
            assert!((y[0] - 0.0).abs() < 1e-12 && (y[1] - 10.0).abs() < 1e-12);
        }
        _ => unreachable!(),
    }
    match ov_conns[1] {
        SeriesSpec::Line { x, y, .. } => {
            assert_eq!(x.len(), 2);
            assert!((x[0] - 0.3).abs() < 1e-12 && (x[1] - 0.3).abs() < 1e-12);
            assert!((y[0] - 10.0).abs() < 1e-12 && (y[1] - 18.0).abs() < 1e-12);
        }
        _ => unreachable!(),
    }
}

#[test]
fn peak_label_fallback_below_uses_uninflated_offset() {
    let mut ax = test_axes();
    let theme = Theme::ultraplot();

    // Pathway 0 has a peak at (1.0, 10.0). Pathway 1 has a bar directly above it at (1.0, 12.2),
    // blocking the preferred Above slot for TS-Low's state label while Below is completely free.
    let pw_low = EnergyPathway::new(vec![
        EnergyState::new("R", 0.0).with_position(0.0),
        EnergyState::transition_state("TS-Low", 10.0).with_position(1.0),
        EnergyState::new("P", 0.0).with_position(2.0),
    ]);
    let pw_high = EnergyPathway::new(vec![
        EnergyState::new("R", 0.0).with_position(0.0),
        EnergyState::transition_state("TS-High", 12.2).with_position(1.0),
        EnergyState::new("P", 20.0).with_position(2.0),
    ]);
    let cfg = EnergyDiagramConfig::default();

    apply_energy_diagram(&mut ax, &[pw_low, pw_high], &cfg, &theme).unwrap();
    assert!(ax.validate().is_ok());

    let ts_low_lbl = ax
        .annotations
        .iter()
        .find(|a| a.text == r"TS-Low$^\ddagger$")
        .expect("TS-Low label present");
    let y_span = 20.0;
    let expected_below = 10.0 - 0.032 * y_span;
    let inflated_below = 10.0 - (0.032 + 0.062) * y_span;

    assert_eq!(ts_low_lbl.valign, TextVAlign::Top);
    assert!(
        (ts_low_lbl.y - expected_below).abs() < 1e-9,
        "expected uninflated Below offset y={expected_below}, got {} (inflated would be {inflated_below})",
        ts_low_lbl.y
    );
}

#[test]
fn bracket_labels_avoid_intermediate_bars_and_other_brackets() {
    let mut ax = test_axes();
    let theme = Theme::ultraplot();

    // Intermediate state sits at x = 1.4, y = 10.0 right where bracket 0 (from 0.0 to 20.0
    // at x = 1.0, y_mid = 10.0) would place its rightward label without collision avoidance.
    let pw = EnergyPathway::new(vec![
        EnergyState::new("R", 0.0).with_position(0.0),
        EnergyState::transition_state("TS", 20.0).with_position(1.0),
        EnergyState::new("Int", 10.0).with_position(1.4),
        EnergyState::new("P", 0.0).with_position(2.5),
    ]);
    let cfg = EnergyDiagramConfig {
        brackets: vec![
            EnergyBracket::new(0, 1).with_label("Barrier A"),
            EnergyBracket::new(0, 1).with_label("Barrier B"),
        ],
        ..Default::default()
    };

    apply_energy_diagram(&mut ax, &[pw], &cfg, &theme).unwrap();
    assert!(ax.validate().is_ok());

    let br_a = ax
        .annotations
        .iter()
        .find(|a| a.text == "Barrier A")
        .expect("Barrier A present");
    let br_b = ax
        .annotations
        .iter()
        .find(|a| a.text == "Barrier B")
        .expect("Barrier B present");

    // Reconstruct estimated boxes for both bracket labels and check against the Int bar
    // (x in [1.19, 1.61], y = 10.0) and against each other.
    let x_span = (2.5 + 0.21) - (0.0 - 0.21);
    let y_span = 20.0;
    let (wa, ha) = estimate_box_size(
        &br_a.text,
        cfg.bracket_fontsize,
        x_span,
        y_span,
        cfg.level_width,
    );
    let (wb, hb) = estimate_box_size(
        &br_b.text,
        cfg.bracket_fontsize,
        x_span,
        y_span,
        cfg.level_width,
    );
    let box_a = make_aligned_box(br_a.x, br_a.y, br_a.align, br_a.valign, wa, ha);
    let box_b = make_aligned_box(br_b.x, br_b.y, br_b.align, br_b.valign, wb, hb);

    let int_bar = LevelBarBox {
        pathway_idx: 0,
        state_idx: 2,
        x_lo: 1.4 - 0.5 * cfg.level_width,
        x_hi: 1.4 + 0.5 * cfg.level_width,
        y: 10.0,
    };
    let bar_clearance = 0.022 * y_span;

    for (name, b) in [("Barrier A", box_a), ("Barrier B", box_b)] {
        let hits_int = b.x_lo < int_bar.x_hi
            && b.x_hi > int_bar.x_lo
            && b.y_lo - bar_clearance < int_bar.y
            && b.y_hi + bar_clearance > int_bar.y;
        assert!(
            !hits_int,
            "{name} box {b:?} should not collide with intermediate level bar {int_bar:?}"
        );
    }
    assert!(
        !box_a.overlaps(&box_b, 0.0, 0.0),
        "two brackets at the same midpoint must not overlap: {box_a:?} vs {box_b:?}"
    );
}

#[test]
fn state_label_matching_formatted_energy_is_not_dropped() {
    let mut ax = test_axes();
    let theme = Theme::ultraplot();

    // State labels equal their formatted energy strings ("0.0" and "12.5").
    let pw1 = EnergyPathway::new(vec![
        EnergyState::new("0.0", 0.0).with_position(0.0),
        EnergyState::new("12.5", 12.5).with_position(1.0),
    ]);
    // Second pathway shares the exact same (0.0, 0.0) endpoint: deduplication should still
    // keep 1 value + 1 label (total 2), not 1 and not 4.
    let pw2 = EnergyPathway::new(vec![
        EnergyState::new("0.0", 0.0).with_position(0.0),
        EnergyState::new("P2", -5.0).with_position(1.0),
    ]);

    apply_energy_diagram(
        &mut ax,
        &[pw1, pw2],
        &EnergyDiagramConfig::default(),
        &theme,
    )
    .unwrap();
    assert!(ax.validate().is_ok());

    let zero_anns: Vec<_> = ax.annotations.iter().filter(|a| a.text == "0.0").collect();
    let twelve_anns: Vec<_> = ax.annotations.iter().filter(|a| a.text == "12.5").collect();
    assert_eq!(
        zero_anns.len(),
        2,
        "expected both energy value and state label for '0.0', deduplicated across pathways"
    );
    assert_eq!(
        twelve_anns.len(),
        2,
        "expected both energy value and state label for '12.5'"
    );
    assert!(
        (zero_anns[0].y - zero_anns[1].y).abs() > 0.1,
        "value and label for '0.0' should not overlap"
    );
}

#[test]
fn dense_multi_pathway_collision_avoidance_uses_2d_search_without_overlap() {
    let mut ax = test_axes();
    let theme = Theme::ultraplot();

    // 5 overlapping pathways all passing through x = 1.0 with tight energies and multi-line labels.
    let pathways: Vec<EnergyPathway> = (0..5)
        .map(|i| {
            let e = 14.6 + 0.2 * (i as f64);
            EnergyPathway::new(vec![
                EnergyState::new("R", 0.0).with_position(0.0),
                EnergyState::transition_state(format!("TS{i}"), e)
                    .with_sublabel(format!("Route {i}"))
                    .with_position(1.0),
                EnergyState::new("P", -5.0).with_position(2.0),
            ])
        })
        .collect();

    let cfg = EnergyDiagramConfig::default();
    apply_energy_diagram(&mut ax, &pathways, &cfg, &theme).unwrap();
    assert!(ax.validate().is_ok());

    // Collect all annotations belonging to the 5 states at x = 1.0 (5 values + 5 labels = 10).
    let cluster: Vec<_> = ax
        .annotations
        .iter()
        .filter(|a| {
            a.text.starts_with("14.") || a.text.starts_with("15.") || a.text.starts_with("TS")
        })
        .collect();
    assert_eq!(cluster.len(), 10);

    // Confirm 2D horizontal nudging engaged for the dense stack.
    assert!(
        cluster.iter().any(|a| (a.x - 1.0).abs() > 1e-6),
        "expected 2D horizontal nudges in dense 5-pathway stack"
    );

    // Verify all 10 annotation boxes in the dense stack are pairwise non-overlapping.
    let x_span = (2.0 + 0.21) - (0.0 - 0.21);
    let y_span = 15.4 - (-5.0);
    let boxes: Vec<PlacedBox> = cluster
        .iter()
        .map(|a| {
            let fs = a.font_size.unwrap_or(cfg.label_fontsize);
            let (w, h) = estimate_box_size(&a.text, fs, x_span, y_span, cfg.level_width);
            make_aligned_box(a.x, a.y, a.align, a.valign, w, h)
        })
        .collect();

    for i in 0..boxes.len() {
        for j in (i + 1)..boxes.len() {
            assert!(
                !boxes[i].overlaps(&boxes[j], 0.0, 0.0),
                "dense stack annotations {} ({:?}) and {} ({:?}) should not overlap",
                cluster[i].text,
                boxes[i],
                cluster[j].text,
                boxes[j]
            );
        }
    }
}
