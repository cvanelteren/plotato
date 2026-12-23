use super::phase::estimate_axes_span;
use super::*;
use crate::chem::test_axes as fresh_axes;

#[test]
fn binary_lever_rule_mass_conservation_and_exact_fractions() {
    let mut ax = fresh_axes();
    let theme = Theme::default();
    let cfg = TieLineConfig {
        drop_y: Some(300.0),
        overall_label: Some("$x_0$".to_string()),
        ..TieLineConfig::default()
    };

    let res = apply_tie_line(&mut ax, 0.20, 0.80, 650.0, 0.35, &cfg, &theme)
        .expect("binary tie-line should succeed");

    assert!(res.on_segment);
    assert_eq!(res.off_line_distance, 0.0);
    // f_alpha = (0.80 - 0.35) / (0.80 - 0.20) = 0.45 / 0.60 = 0.75
    assert!((res.f_alpha - 0.75).abs() < 1e-12);
    assert!((res.f_beta - 0.25).abs() < 1e-12);
    assert!((res.f_alpha + res.f_beta - 1.0).abs() < 1e-15);

    // Verify bracket annotations contain expected percentage labels.
    let texts: Vec<&str> = ax.annotations.iter().map(|a| a.text.as_str()).collect();
    assert!(texts.iter().any(|t| t.contains("75.0%")));
    assert!(texts.iter().any(|t| t.contains("25.0%")));
    assert!(texts.iter().any(|t| t.contains("$x_0$")));
    assert!(ax.validate().is_ok());

    // Reversed endpoint ordering (x_alpha > x_beta) still conserves mass.
    let rev = compute_lever_rule(0.80, 0.20, 0.35, 650.0).expect("reversed endpoints valid");
    assert!((rev.f_alpha - 0.25).abs() < 1e-12);
    assert!((rev.f_beta - 0.75).abs() < 1e-12);
    assert!((rev.f_alpha + rev.f_beta - 1.0).abs() < 1e-15);
}

#[test]
fn ternary_lever_rule_mass_conservation_and_collinear_projection() {
    let mut ax = fresh_axes();
    let theme = Theme::default();
    let cfg = TieLineConfig::default();

    // Alpha = (0.10, 0.80, 0.10), Beta = (0.50, 0.10, 0.40)
    // Overall = 0.65 * Alpha + 0.35 * Beta = (0.24, 0.555, 0.205)
    let alpha = (0.10, 0.80, 0.10);
    let beta = (0.50, 0.10, 0.40);
    let overall = (
        0.65 * alpha.0 + 0.35 * beta.0,
        0.65 * alpha.1 + 0.35 * beta.1,
        0.65 * alpha.2 + 0.35 * beta.2,
    );

    let res = apply_ternary_tie_line(&mut ax, alpha, beta, overall, &cfg, &theme)
        .expect("ternary tie-line should succeed");

    assert!(res.on_segment);
    assert!(res.off_line_distance < 1e-12);
    assert!((res.f_alpha - 0.65).abs() < 1e-12);
    assert!((res.f_beta - 0.35).abs() < 1e-12);
    assert!((res.f_alpha + res.f_beta - 1.0).abs() < 1e-15);

    // Scale invariance (percentage inputs summing to 100 give identical fractions).
    let pct_res = compute_ternary_lever_rule(
        (10.0, 80.0, 10.0),
        (50.0, 10.0, 40.0),
        (24.0, 55.5, 20.5),
        Some(100.0),
    )
    .expect("percentage barycentric inputs valid");
    assert!((pct_res.f_alpha - 0.65).abs() < 1e-12);
    assert!((pct_res.f_beta - 0.35).abs() < 1e-12);
    assert!((pct_res.f_alpha + pct_res.f_beta - 1.0).abs() < 1e-15);
    assert!(ax.validate().is_ok());
}

#[test]
fn tie_line_rejects_nan_and_coincident_endpoints_gracefully() {
    let mut ax = fresh_axes();
    let theme = Theme::default();
    let cfg = TieLineConfig::default();

    assert!(apply_tie_line(&mut ax, f64::NAN, 0.8, 500.0, 0.4, &cfg, &theme).is_err());
    assert!(apply_tie_line(&mut ax, 0.5, 0.5, 500.0, 0.5, &cfg, &theme).is_err());
    assert!(
        apply_ternary_tie_line(
            &mut ax,
            (0.0, 0.0, 0.0),
            (0.5, 0.25, 0.25),
            (0.25, 0.25, 0.5),
            &cfg,
            &theme,
        )
        .is_err()
    );
    assert!(
        apply_ternary_tie_line(
            &mut ax,
            (0.2, 0.3, 0.5),
            (0.2, 0.3, 0.5),
            (0.2, 0.3, 0.5),
            &cfg,
            &theme,
        )
        .is_err()
    );
}

#[test]
fn molecule2d_renders_all_six_bond_orders_and_cpk_colors() {
    // Construct a synthetic molecule showcasing all 6 BondOrder variants and all CPK elements.
    let atoms = vec![
        Atom2D::new("C", 0.0, 0.0), // 0: interior chiral-like carbon (degree 4 -> implicit)
        Atom2D::new("O", 1.4, 0.0), // 1: red
        Atom2D::new("N", -1.4, 0.0), // 2: blue
        Atom2D::new("S", 0.0, 1.4), // 3: amber
        Atom2D::new("Cl", 0.0, -1.4), // 4: green
        Atom2D::new("P", 2.8, 0.0), // 5: orange
        Atom2D::new("F", -2.8, 0.0), // 6: green
    ];
    let bonds = vec![
        Bond2D::new(0, 1, BondOrder::Single),
        Bond2D::new(0, 2, BondOrder::Double),
        Bond2D::new(2, 6, BondOrder::Triple),
        Bond2D::new(1, 5, BondOrder::Aromatic),
        Bond2D::new(0, 3, BondOrder::Wedge),
        Bond2D::new(0, 4, BondOrder::Dash),
    ];
    let mol = Molecule2D::new(atoms, bonds);

    let mut ax = fresh_axes();
    let theme = Theme::default();
    let cfg = Molecule2DConfig {
        dash_count: 6,
        ..Molecule2DConfig::default()
    };
    apply_molecule2d(&mut ax, &mol, &cfg, &theme).expect("molecule2d should render");

    // Wedge emits 1 filled FillBetween triangle honoring zorder (no overlay PatchSpec::Polygon).
    let wedge_fills: Vec<i32> = ax
        .series
        .iter()
        .filter_map(|s| match s {
            SeriesSpec::FillBetween { zorder, .. } => Some(*zorder),
            _ => None,
        })
        .collect();
    assert_eq!(
        wedge_fills,
        vec![10],
        "Wedge bond must emit a FillBetween triangle at default zorder 10"
    );
    assert!(
        ax.patches.is_empty(),
        "Wedge bond should not emit a PatchSpec::Polygon overlay"
    );

    // Expected line series count:
    // Single (1) + Double (2) + Triple (3) + Aromatic (2: 1 solid + 1 dashed) + Dash (6 hashes) = 14
    let line_count = ax
        .series
        .iter()
        .filter(|s| matches!(s, SeriesSpec::Line { .. }))
        .count();
    assert_eq!(line_count, 14);

    // Aromatic must emit at least one dashed line series.
    let dashed_count = ax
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
        .count();
    assert_eq!(dashed_count, 1);

    // Interior carbon (index 0, degree 4) is skeletal implicit; 6 heteroatoms are labeled.
    assert_eq!(ax.annotations.len(), 6);
    assert!(ax.annotations.iter().all(|a| a.text != "C"));
    // Every visible atom label carries a white halo.
    assert!(
        ax.annotations
            .iter()
            .all(|a| a.border_color == Some(Color::WHITE) && a.border_width > 0.0)
    );

    // Verify CPK colors for O, N, S, F, Cl, P.
    let find_color = |sym: &str| {
        ax.annotations
            .iter()
            .find(|a| a.text == sym)
            .and_then(|a| a.color)
            .expect("heteroatom label present")
    };
    let ink = theme.label_color;
    assert_eq!(find_color("O"), cpk_color("O", ink));
    assert_eq!(find_color("N"), cpk_color("N", ink));
    assert_eq!(find_color("S"), cpk_color("S", ink));
    assert_eq!(find_color("Cl"), cpk_color("Cl", ink));
    assert_eq!(find_color("F"), cpk_color("F", ink));
    assert_eq!(find_color("P"), cpk_color("P", ink));
    assert_eq!(cpk_color("F", ink), cpk_color("Cl", ink));
    assert_ne!(cpk_color("O", ink), cpk_color("N", ink));
    assert!(ax.validate().is_ok());
}

#[test]
fn molecule2d_presets_and_placements_validate_cleanly() {
    let theme = Theme::default();
    let presets = [
        Molecule2D::benzene(),
        Molecule2D::caffeine(),
        Molecule2D::aspirin(),
        Molecule2D::water(),
    ];

    for mol in &presets {
        // 1. Direct placement
        let mut ax_direct = fresh_axes();
        apply_molecule2d(
            &mut ax_direct,
            mol,
            &Molecule2DConfig {
                show_title: true,
                ..Molecule2DConfig::default()
            },
            &theme,
        )
        .expect("direct preset render");
        assert!(ax_direct.validate().is_ok());

        // 2. DataBox placement
        let mut ax_box = fresh_axes();
        apply_molecule2d(
            &mut ax_box,
            mol,
            &Molecule2DConfig {
                placement: MoleculePlacement::DataBox {
                    x: 10.0,
                    y: 20.0,
                    width: 40.0,
                    height: 30.0,
                },
                box_facecolor: Some(Color::WHITE.with_alpha(0.9)),
                box_edgecolor: Some(Color::from_srgb_u8(0x94, 0xa3, 0xb8)),
                ..Molecule2DConfig::default()
            },
            &theme,
        )
        .expect("databox preset render");
        assert!(ax_box.validate().is_ok());

        // 3. AxesInset placement
        let mut ax_inset = fresh_axes();
        apply_molecule2d(
            &mut ax_inset,
            mol,
            &Molecule2DConfig {
                placement: MoleculePlacement::AxesInset {
                    bounds_frac: [0.58, 0.56, 0.38, 0.38],
                },
                show_title: true,
                ..Molecule2DConfig::default()
            },
            &theme,
        )
        .expect("inset preset render");
        assert_eq!(ax_inset.insets.len(), 1);
        assert!(ax_inset.validate().is_ok());
    }

    // Benzene has 6 implicit ring carbons -> zero atom text annotations when show_title=false.
    let mut ax_benz = fresh_axes();
    apply_molecule2d(
        &mut ax_benz,
        &Molecule2D::benzene(),
        &Molecule2DConfig::default(),
        &theme,
    )
    .expect("benzene render");
    assert!(ax_benz.annotations.is_empty());
    assert_eq!(ax_benz.series.len(), 12); // 6 aromatic bonds * (1 solid + 1 dashed)
}

#[test]
fn molecule2d_handles_empty_and_invalid_inputs_without_panicking() {
    let mut ax = fresh_axes();
    let theme = Theme::default();
    let cfg = Molecule2DConfig::default();

    // Empty molecule is a clean no-op.
    let empty = Molecule2D::new(vec![], vec![]);
    assert!(apply_molecule2d(&mut ax, &empty, &cfg, &theme).is_ok());

    // NaN atom coordinate returns Err instead of panicking.
    let bad_coord = Molecule2D::new(vec![Atom2D::new("O", f64::NAN, 0.0)], vec![]);
    assert!(apply_molecule2d(&mut ax, &bad_coord, &cfg, &theme).is_err());

    // Out-of-bounds bond atom index returns Err.
    let bad_bond = Molecule2D::new(
        vec![Atom2D::new("C", 0.0, 0.0)],
        vec![Bond2D::new(0, 5, BondOrder::Single)],
    );
    assert!(apply_molecule2d(&mut ax, &bad_bond, &cfg, &theme).is_err());

    // Invalid bond order string returns Err.
    assert!(BondOrder::from_name("quadruple").is_err());
    assert_eq!(
        BondOrder::from_name("aromatic").unwrap(),
        BondOrder::Aromatic
    );
    assert_eq!(BondOrder::from_name("wedge").unwrap(), BondOrder::Wedge);
    assert_eq!(BondOrder::from_name("dash").unwrap(), BondOrder::Dash);
}

#[test]
fn ternary_non_collinear_composition_gates_on_segment_and_suppresses_brackets() {
    let mut ax = fresh_axes();
    let theme = Theme::default();
    let cfg = TieLineConfig {
        show_brackets: true,
        ..TieLineConfig::default()
    };

    // Non-collinear composition in the perpendicular strip between alpha and beta:
    // projection f_alpha == 0.5, yet off_line_distance ~ 0.606 violates mass conservation.
    let res = apply_ternary_tie_line(
        &mut ax,
        (0.8, 0.1, 0.1),
        (0.1, 0.8, 0.1),
        (0.1, 0.1, 0.8),
        &cfg,
        &theme,
    )
    .expect("off-line ternary tie-line computes projection without error");

    assert!((res.f_alpha - 0.5).abs() < 1e-12);
    assert!(
        res.off_line_distance > 0.5,
        "expected large off_line_distance, got {}",
        res.off_line_distance
    );
    assert!(
        !res.on_segment,
        "non-collinear ternary composition must report on_segment = false"
    );
    // No lever-arm percentage annotations should be emitted when mass balance fails.
    assert!(
        ax.annotations.is_empty(),
        "off-line ternary composition must not draw false lever-arm brackets"
    );
    assert!(ax.validate().is_ok());

    // Even a small 0.01 off-line perturbation must fail collinearity gating.
    let slightly_off =
        compute_ternary_lever_rule((0.1, 0.8, 0.1), (0.5, 0.1, 0.4), (0.26, 0.54, 0.20), None)
            .expect("perturbed projection succeeds");
    assert!(slightly_off.off_line_distance > 0.01);
    assert!(!slightly_off.on_segment);
}

#[test]
fn databox_backdrop_uses_lower_zorder_series_and_no_overlay_rect_patch() {
    let mut ax = fresh_axes();
    let theme = Theme::default();
    let cfg = Molecule2DConfig {
        placement: MoleculePlacement::DataBox {
            x: 2.0,
            y: 5.0,
            width: 10.0,
            height: 8.0,
        },
        box_facecolor: Some(Color::WHITE),
        box_edgecolor: Some(Color::BLACK),
        box_edgewidth: 1.2,
        zorder: Some(15),
        ..Molecule2DConfig::default()
    };

    apply_molecule2d(&mut ax, &Molecule2D::benzene(), &cfg, &theme)
        .expect("DataBox render should succeed");

    assert!(
        ax.patches.is_empty(),
        "DataBox must not emit overlay PatchSpec::Rect on top of bonds"
    );

    let mut backdrop_fills = 0usize;
    let mut backdrop_borders = 0usize;
    let mut bond_zorders = Vec::new();
    for s in &ax.series {
        match s {
            SeriesSpec::FillBetween {
                x, y1, y2, zorder, ..
            } if *zorder == 14 => {
                assert_eq!(x, &vec![2.0, 12.0]);
                assert_eq!(y1, &vec![5.0, 5.0]);
                assert_eq!(y2, &vec![13.0, 13.0]);
                backdrop_fills += 1;
            }
            SeriesSpec::Line { x, y, zorder, .. } if *zorder == 14 => {
                assert_eq!(x.len(), 5);
                assert_eq!(y.len(), 5);
                assert_eq!(x.first(), x.last());
                assert_eq!(y.first(), y.last());
                backdrop_borders += 1;
            }
            SeriesSpec::Line { zorder, .. } | SeriesSpec::FillBetween { zorder, .. } => {
                bond_zorders.push(*zorder);
            }
            _ => {}
        }
    }
    assert_eq!(backdrop_fills, 1, "expected 1 FillBetween backdrop");
    assert_eq!(backdrop_borders, 1, "expected 1 closed 5-point Line border");
    assert_eq!(bond_zorders.len(), 12);
    assert!(
        bond_zorders.iter().all(|&z| z == 15),
        "all molecule bonds must draw strictly above backdrop zorder 14"
    );
    assert!(ax.validate().is_ok());
}

#[test]
fn visible_endpoints_do_not_double_trim_double_aromatic_or_triple_bonds() {
    let theme = Theme::default();

    // 1. Caffeine endocyclic C8=N9 double bond: C8 is implicit (t1=0), N9 is visible (t2=0.24*L).
    // Inner parallel bond should have length L - 0.14*L - 0.24*L = 0.62*L (not 0.48*L).
    let caff = Molecule2D::caffeine();
    let mut ax_caff = fresh_axes();
    apply_molecule2d(&mut ax_caff, &caff, &Molecule2DConfig::default(), &theme)
        .expect("caffeine render");

    let p_c8 = (caff.atoms[7].x, caff.atoms[7].y);
    let p_n9 = (caff.atoms[8].x, caff.atoms[8].y);
    let bond_len = (p_n9.0 - p_c8.0).hypot(p_n9.1 - p_c8.1);
    let line_lens: Vec<f64> = ax_caff
        .series
        .iter()
        .filter_map(|s| match s {
            SeriesSpec::Line { x, y, .. } if x.len() == 2 => Some((x[1] - x[0]).hypot(y[1] - y[0])),
            _ => None,
        })
        .collect();
    let expected_c8_n9_inner = bond_len * (1.0 - 0.14 - 0.24);
    assert!(
        line_lens
            .iter()
            .any(|&d| (d - expected_c8_n9_inner).abs() < 1e-6),
        "expected C8=N9 inner bond length ~{expected_c8_n9_inner:.4}, got {line_lens:?}"
    );

    // 2. Benzene with show_all_carbons=true: t1 = t2 = 0.24*L > 0.14*L, so inner dashed
    // aromatic bonds must keep full eff_len = 0.52*L (no double-trim to 0.24*L).
    let benz = Molecule2D::benzene();
    let mut ax_benz = fresh_axes();
    apply_molecule2d(
        &mut ax_benz,
        &benz,
        &Molecule2DConfig {
            show_all_carbons: true,
            ..Molecule2DConfig::default()
        },
        &theme,
    )
    .expect("benzene show_all_carbons render");
    let benz_edge = (benz.atoms[1].x - benz.atoms[0].x).hypot(benz.atoms[1].y - benz.atoms[0].y);
    let expected_eff = benz_edge * (1.0 - 2.0 * 0.24);
    for s in &ax_benz.series {
        if let SeriesSpec::Line {
            x,
            y,
            linestyle: LineStyle::Dashed,
            ..
        } = s
        {
            let d = (x[1] - x[0]).hypot(y[1] - y[0]);
            assert!(
                (d - expected_eff).abs() < 1e-6,
                "aromatic inner line was double-trimmed: expected {expected_eff:.4}, got {d:.4}"
            );
        }
    }

    // 3. Triple bond C#N with show_all_carbons=true: flanking lines must match eff_len = 0.52*L.
    let cn = Molecule2D::new(
        vec![Atom2D::new("C", 0.0, 0.0), Atom2D::new("N", 1.4, 0.0)],
        vec![Bond2D::new(0, 1, BondOrder::Triple)],
    );
    let mut ax_cn = fresh_axes();
    apply_molecule2d(
        &mut ax_cn,
        &cn,
        &Molecule2DConfig {
            show_all_carbons: true,
            ..Molecule2DConfig::default()
        },
        &theme,
    )
    .expect("triple bond render");
    let expected_cn_eff = 1.4 * (1.0 - 2.0 * 0.24);
    assert_eq!(ax_cn.series.len(), 3);
    for s in &ax_cn.series {
        if let SeriesSpec::Line { x, y, .. } = s {
            let d = (x[1] - x[0]).hypot(y[1] - y[0]);
            assert!(
                (d - expected_cn_eff).abs() < 1e-6,
                "triple bond line double-trimmed: expected {expected_cn_eff:.4}, got {d:.4}"
            );
        }
    }
}

#[test]
fn ring_detection_handles_macrocycles_and_concave_rings() {
    let theme = Theme::default();

    // 1. 12-membered aromatic macrocycle (> 8 atoms) must orient every dashed inner bond
    // strictly closer to the ring center (0, 0) than its outer perimeter bond.
    let r = 3.0;
    let n = 12usize;
    let atoms_macro: Vec<Atom2D> = (0..n)
        .map(|k| {
            let theta = 2.0 * std::f64::consts::PI * (k as f64) / (n as f64);
            Atom2D::new("C", r * theta.cos(), r * theta.sin())
        })
        .collect();
    let bonds_macro: Vec<Bond2D> = (0..n)
        .map(|k| Bond2D::new(k, (k + 1) % n, BondOrder::Aromatic))
        .collect();
    let macrocycle = Molecule2D::new(atoms_macro, bonds_macro);
    let mut ax_macro = fresh_axes();
    apply_molecule2d(
        &mut ax_macro,
        &macrocycle,
        &Molecule2DConfig::default(),
        &theme,
    )
    .expect("macrocycle render");

    let mut solid_radii = Vec::new();
    let mut dashed_radii = Vec::new();
    for s in &ax_macro.series {
        if let SeriesSpec::Line {
            x, y, linestyle, ..
        } = s
        {
            let mx = 0.5 * (x[0] + x[1]);
            let my = 0.5 * (y[0] + y[1]);
            let rad = mx.hypot(my);
            if *linestyle == LineStyle::Dashed {
                dashed_radii.push(rad);
            } else {
                solid_radii.push(rad);
            }
        }
    }
    assert_eq!(solid_radii.len(), n);
    assert_eq!(dashed_radii.len(), n);
    for (sr, dr) in solid_radii.iter().zip(dashed_radii.iter()) {
        assert!(
            dr < sr,
            "macrocycle aromatic inner bond must lie inside ring (dr={dr:.4} >= sr={sr:.4})"
        );
    }

    // 2. Concave U-shaped 6-ring where the unweighted centroid lies on the wrong (notch)
    // side of indented edge 3->4: (3,4) -> (2,1).
    // Signed area is +22 (CCW), so inward normal of 3->4 points down-right (+x, -y),
    // strictly inside the right arm of the U, NOT up-left into the notch!
    let concave_atoms = vec![
        Atom2D::new("C", 0.0, 0.0),
        Atom2D::new("C", 4.0, 0.0),
        Atom2D::new("C", 4.0, 4.0),
        Atom2D::new("C", 3.0, 4.0),
        Atom2D::new("C", 2.0, 1.0),
        Atom2D::new("C", 1.0, 4.0),
    ];
    let concave_bonds = vec![
        Bond2D::new(0, 1, BondOrder::Single),
        Bond2D::new(1, 2, BondOrder::Single),
        Bond2D::new(2, 3, BondOrder::Single),
        Bond2D::new(3, 4, BondOrder::Double),
        Bond2D::new(4, 5, BondOrder::Single),
        Bond2D::new(5, 0, BondOrder::Single),
    ];
    let concave = Molecule2D::new(concave_atoms, concave_bonds);
    let mut ax_conc = fresh_axes();
    apply_molecule2d(&mut ax_conc, &concave, &Molecule2DConfig::default(), &theme)
        .expect("concave ring render");

    // Bond 3->4 is index 3, so its outer segment is ax_conc.series[3] and inner segment is [4].
    let (outer_mid, inner_mid) = match (&ax_conc.series[3], &ax_conc.series[4]) {
        (SeriesSpec::Line { x: ox, y: oy, .. }, SeriesSpec::Line { x: ix, y: iy, .. }) => (
            (0.5 * (ox[0] + ox[1]), 0.5 * (oy[0] + oy[1])),
            (0.5 * (ix[0] + ix[1]), 0.5 * (iy[0] + iy[1])),
        ),
        other => panic!("expected two Line segments for concave double bond, got {other:?}"),
    };
    // Inward shift from (2.5, 2.5) must move toward +x and -y (into the solid right arm).
    assert!(
        inner_mid.0 > outer_mid.0 && inner_mid.1 < outer_mid.1,
        "concave double bond flipped into notch: outer={outer_mid:?}, inner={inner_mid:?}"
    );
}

#[test]
fn wedge_honors_zorder_all_orientations_and_nan_alpha_is_sanitized() {
    let theme = Theme::default();
    // Test horizontal right, horizontal left, vertical up, vertical down, and diagonal wedges.
    let atoms = vec![
        Atom2D::new("C", 0.0, 0.0),
        Atom2D::new("H", 1.4, 0.0),
        Atom2D::new("H", -1.4, 0.0),
        Atom2D::new("H", 0.0, 1.4),
        Atom2D::new("H", 0.0, -1.4),
        Atom2D::new("H", 1.0, 1.0),
    ];
    let bonds = vec![
        Bond2D::new(0, 1, BondOrder::Wedge),
        Bond2D::new(0, 2, BondOrder::Wedge),
        Bond2D::new(0, 3, BondOrder::Wedge),
        Bond2D::new(0, 4, BondOrder::Wedge),
        Bond2D::new(0, 5, BondOrder::Wedge),
    ];
    let mol = Molecule2D::new(atoms, bonds);

    let mut ax = fresh_axes();
    let cfg = Molecule2DConfig {
        zorder: Some(25),
        alpha: f32::NAN,
        ..Molecule2DConfig::default()
    };
    apply_molecule2d(&mut ax, &mol, &cfg, &theme).expect("wedges render with NaN alpha");
    assert!(ax.patches.is_empty());

    let fills: Vec<(i32, f32, usize)> = ax
        .series
        .iter()
        .filter_map(|s| match s {
            SeriesSpec::FillBetween {
                x, alpha, zorder, ..
            } => Some((*zorder, *alpha, x.len())),
            _ => None,
        })
        .collect();
    assert_eq!(fills.len(), 5);
    assert!(
        fills
            .iter()
            .all(|&(z, a, len)| z == 25 && a == 1.0 && (len == 2 || len == 3))
    );
    assert!(ax.validate().is_ok());

    // Verify NaN alpha is also sanitized in DataBox and AxesInset frames.
    let mut ax_box = fresh_axes();
    apply_molecule2d(
        &mut ax_box,
        &Molecule2D::water(),
        &Molecule2DConfig {
            placement: MoleculePlacement::DataBox {
                x: 0.0,
                y: 0.0,
                width: 10.0,
                height: 10.0,
            },
            box_facecolor: Some(Color::WHITE),
            box_edgecolor: Some(Color::BLACK),
            alpha: f32::NAN,
            ..Molecule2DConfig::default()
        },
        &theme,
    )
    .expect("DataBox with NaN alpha should succeed");
    for s in &ax_box.series {
        match s {
            SeriesSpec::FillBetween { alpha, .. } | SeriesSpec::Line { alpha, .. } => {
                assert!(alpha.is_finite() && *alpha == 1.0);
            }
            _ => {}
        }
    }

    let mut ax_inset = fresh_axes();
    apply_molecule2d(
        &mut ax_inset,
        &Molecule2D::water(),
        &Molecule2DConfig {
            placement: MoleculePlacement::AxesInset {
                bounds_frac: [0.5, 0.5, 0.4, 0.4],
            },
            box_edgecolor: Some(Color::BLACK),
            alpha: f32::INFINITY,
            ..Molecule2DConfig::default()
        },
        &theme,
    )
    .expect("AxesInset with Inf alpha should succeed");
    for p in &ax_inset.insets[0].axes.patches {
        if let PatchSpec::Rect { alpha, .. } = p {
            assert!(alpha.is_finite() && *alpha == 1.0);
        }
    }
}

#[test]
fn tie_line_span_estimation_drop_label_clearance_and_ternary_scale() {
    let theme = Theme::default();

    // 1. estimate_axes_span includes FillBetween and PatchSpec bounds.
    let mut ax_span = fresh_axes();
    ax_span.series.push(SeriesSpec::FillBetween {
        x: vec![0.0, 1.0],
        y1: vec![200.0, 200.0],
        y2: vec![1000.0, 1000.0],
        color: Color::WHITE,
        alpha: 0.5,
        edgecolor: None,
        edgewidth: 0.0,
        label: None,
        hatch: HatchPattern::None,
        zorder: 1,
    });
    ax_span.patches.push(PatchSpec::Rect {
        x: 0.0,
        y: 100.0,
        width: 2.0,
        height: 1100.0,
        facecolor: Color::TRANSPARENT,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        hatch: HatchPattern::None,
        zorder: None,
    });
    let (x_sp, y_sp) = estimate_axes_span(&ax_span, &[]);
    assert!((x_sp - 2.0).abs() < 1e-12);
    assert!((y_sp - 1100.0).abs() < 1e-12);

    // 2. Degenerate high-temperature tie-line without ylim or drop_y uses scale-aware y_span
    // (1000 * 0.25 = 250.0) instead of collapsing to 1.0.
    let mut ax_hi_t = fresh_axes();
    apply_tie_line(
        &mut ax_hi_t,
        0.2,
        0.8,
        1000.0,
        0.4,
        &TieLineConfig::default(),
        &theme,
    )
    .expect("high-T tie-line should succeed");
    let bracket_y_max = ax_hi_t
        .series
        .iter()
        .filter_map(|s| match s {
            SeriesSpec::Line { y, .. } if y.len() == 4 => y.get(1).copied(),
            _ => None,
        })
        .fold(f64::NEG_INFINITY, f64::max);
    // bracket_offset = 0.06, y_span = 250.0 -> bracket bar at 1000 + 15.0 = 1015.0
    assert!(
        (bracket_y_max - 1015.0).abs() < 1e-6,
        "expected scale-aware bracket y ~1015.0, got {bracket_y_max}"
    );

    // 3. overall_label clears vertical drop-line at x0 (both with and without brackets).
    let mut ax_drop = fresh_axes();
    apply_tie_line(
        &mut ax_drop,
        0.20,
        0.80,
        650.0,
        0.35,
        &TieLineConfig {
            drop_y: Some(300.0),
            overall_label: Some("$x_0$".to_string()),
            bracket_offset: 0.06,
            show_brackets: true,
            ..TieLineConfig::default()
        },
        &theme,
    )
    .expect("tie-line with drop_y and brackets should succeed");
    let x0_ann = ax_drop
        .annotations
        .iter()
        .find(|a| a.text == "$x_0$")
        .expect("overall_label present");
    assert!(
        x0_ann.x > 0.35,
        "overall_label should shift right into longer arm to clear drop-line at x0=0.35, got x={}",
        x0_ann.x
    );
    assert_eq!(x0_ann.align, TextAlign::Left);

    let mut ax_drop_nobracket = fresh_axes();
    apply_tie_line(
        &mut ax_drop_nobracket,
        0.20,
        0.80,
        650.0,
        0.35,
        &TieLineConfig {
            drop_y: Some(300.0),
            overall_label: Some("$x_0$".to_string()),
            bracket_offset: 0.06,
            show_brackets: false,
            ..TieLineConfig::default()
        },
        &theme,
    )
    .expect("tie-line with drop_y and no brackets should succeed");
    let x0_ann_above = ax_drop_nobracket
        .annotations
        .iter()
        .find(|a| a.text == "$x_0$")
        .expect("overall_label present");
    assert!(
        x0_ann_above.y > 650.0,
        "without brackets, overall_label should flip above tie-line to clear downward drop-line"
    );

    // 4. ternary_scale validates invalid scales and enables trace-scale (1e-15) compositions.
    assert!(
        compute_ternary_lever_rule(
            (0.1, 0.8, 0.1),
            (0.5, 0.1, 0.4),
            (0.24, 0.555, 0.205),
            Some(0.0)
        )
        .is_err()
    );
    assert!(
        compute_ternary_lever_rule(
            (0.1, 0.8, 0.1),
            (0.5, 0.1, 0.4),
            (0.24, 0.555, 0.205),
            Some(f64::NAN)
        )
        .is_err()
    );
    let trace = compute_ternary_lever_rule(
        (0.1e-15, 0.8e-15, 0.1e-15),
        (0.5e-15, 0.1e-15, 0.4e-15),
        (0.24e-15, 0.555e-15, 0.205e-15),
        Some(1e-15),
    )
    .expect("trace-scale ternary lever rule should succeed with matching ternary_scale");
    assert!(trace.on_segment);
    assert!((trace.f_alpha - 0.65).abs() < 1e-12);
    assert!((trace.f_beta - 0.35).abs() < 1e-12);
}
