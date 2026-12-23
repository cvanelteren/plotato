use super::*;
use crate::spec::FigureSpec;

fn fresh_axes() -> (AxesSpec, Theme) {
    let fig = FigureSpec::subplots(1, 1);
    (fig.axes[0].clone(), fig.theme)
}

// -----------------------------------------------------------------------
// Logicle biexponential transform tests
// -----------------------------------------------------------------------

#[test]
fn logicle_roundtrip_accuracy_below_1e_8() {
    let param_sets = [
        LogicleParams::default(),
        LogicleParams::new(262_144.0, 4.5, 0.5, 0.0),
        LogicleParams::new(262_144.0, 4.5, 0.5, 0.5),
        LogicleParams::new(10_000.0, 4.0, 0.75, 0.0),
        LogicleParams::new(1_000_000.0, 5.0, 0.0, 0.0),
        LogicleParams::new(65_536.0, 4.5, 1.0, 0.25),
    ];

    let raw_values = [
        -2500.0, -500.0, -50.0, -1.0, -1e-4, 0.0, 1e-4, 1.0, 25.0, 500.0, 5000.0, 50_000.0,
        262_144.0,
    ];

    for params in &param_sets {
        let tr = LogicleTransform::new(params).expect("valid logicle params");

        // Zero maps identically to x1 = (W + A) / (M + A), and T maps to 1.0.
        let y_zero = logicle_forward(0.0, params);
        let expected_x1 = (params.w + params.a) / (params.m + params.a);
        assert!(
            (y_zero - expected_x1).abs() < 1e-12,
            "zero mismatch: {y_zero} vs {expected_x1}"
        );
        assert!((logicle_inverse(y_zero, params)).abs() < 1e-12);

        let y_top = logicle_forward(params.t, params);
        assert!(
            (y_top - 1.0).abs() < 1e-10,
            "top-of-scale mismatch: {y_top} vs 1.0"
        );
        assert!((logicle_inverse(1.0, params) - params.t).abs() < 1e-7);

        // Strictly monotone and accurate roundtrip across negative/zero/positive intensities.
        let mut prev_y = f64::NEG_INFINITY;
        for &x in &raw_values {
            let y = tr.forward(x);
            assert!(y.is_finite(), "forward({x}) not finite for {params:?}");
            assert!(y > prev_y, "logicle_forward must be strictly increasing");
            prev_y = y;

            let x_back = tr.inverse(y);
            let abs_err = (x_back - x).abs();
            let rel_err = abs_err / (1.0 + x.abs());
            assert!(
                rel_err < 1e-9,
                "roundtrip error too large for x={x} ({params:?}): got {x_back}, rel_err={rel_err}"
            );

            // Verify inverse -> forward roundtrip as well (< 1e-8).
            let y_back = logicle_forward(x_back, params);
            assert!(
                (y_back - y).abs() < 1e-8,
                "display roundtrip error: {y_back} vs {y}"
            );
        }
    }
}

#[test]
fn logicle_handles_non_finite_and_invalid_params_safely() {
    let p = LogicleParams::default();
    assert!(logicle_forward(f64::NAN, &p).is_nan());
    assert!(logicle_inverse(f64::NAN, &p).is_nan());
    assert!(logicle_forward(f64::INFINITY, &p).is_infinite());
    assert!(logicle_inverse(f64::NEG_INFINITY, &p).is_infinite());

    let bad = LogicleParams::new(-100.0, 4.5, 0.5, 0.0);
    assert!(LogicleTransform::new(&bad).is_err());
    assert!(logicle_forward(100.0, &bad).is_nan());
    assert!(logicle_inverse(0.5, &bad).is_nan());

    // Domain validation matches scale.rs (2*W < M and W + A < M).
    assert!(LogicleTransform::new(&LogicleParams::new(262_144.0, 4.5, 2.5, 1.0)).is_err());
    assert!(LogicleTransform::new(&LogicleParams::new(262_144.0, 4.5, 0.5, 4.0)).is_err());

    // Large |x| does not overflow/diverge and matches scale.rs bit-for-bit.
    let tr = LogicleTransform::new(&p).unwrap();
    let scale = crate::scale::ScaleKind::logicle_default();
    for &x in &[-1e300, -1e100, -1e-14, 0.0, 4e-14, 5e-14, 1e100, 1e300] {
        let y_bio = tr.forward(x);
        let y_scale = crate::scale::scale_forward(x, &scale);
        assert!(y_bio.is_finite(), "forward({x}) not finite");
        assert_eq!(y_bio.to_bits(), y_scale.to_bits());
    }
    assert!(tr.forward(4e-14) <= tr.forward(5e-14));
    assert!(tr.forward(f64::MAX).is_finite());
    assert!(tr.forward(-f64::MAX).is_finite());
}

#[test]
fn point_in_polygon_cytometry_diagonal_tiny_and_huge_coords() {
    // 1. Cytometry-scale [0, 262_144]^2 diagonal quad: exact boundary points must be inside.
    let cyto_quad = [
        [0.0, 0.0],
        [262_144.0, 131_072.0],
        [262_144.0, 262_144.0],
        [131_072.0, 262_144.0],
    ];
    for i in 0..cyto_quad.len() {
        let a = cyto_quad[i];
        let b = cyto_quad[(i + 1) % cyto_quad.len()];
        for &t in &[0.0, 0.1, 0.3, 1.0 / 3.0, 0.7, 0.9, 1.0] {
            let p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
            assert!(
                point_in_polygon(p, &cyto_quad),
                "missed diagonal boundary point {p:?} on edge {a:?}->{b:?}"
            );
        }
    }
    assert!(point_in_polygon([150_000.0, 150_000.0], &cyto_quad));
    assert!(!point_in_polygon([200_000.0, 50_000.0], &cyto_quad));

    // 2. Tiny polygon (side 1e-9): fixed 1e-11 eps must NOT inflate outside points as inside.
    let tiny = [[0.0, 0.0], [1e-9, 0.0], [1e-9, 1e-9], [0.0, 1e-9]];
    assert!(point_in_polygon([0.5e-9, 0.5e-9], &tiny));
    assert!(point_in_polygon([0.5e-9, 0.0], &tiny));
    assert!(!point_in_polygon([1.05e-9, 0.5e-9], &tiny));
    assert!(!point_in_polygon([0.5e-9, -1e-11], &tiny));

    // 3. Large coordinates (>= 1e155 and opposite-sign near f64::MAX) must not overflow.
    let huge = [[0.0, 0.0], [1e200, 0.0], [1e200, 1e200], [0.0, 1e200]];
    assert!(point_in_polygon([0.5e200, 0.5e200], &huge));
    assert!(point_in_polygon([1e200, 0.5e200], &huge));
    assert!(!point_in_polygon([1.5e200, 0.5e200], &huge));

    let extreme = [
        [-1e308, -1e308],
        [1e308, -1e308],
        [1e308, 1e308],
        [-1e308, 1e308],
    ];
    assert!(point_in_polygon([0.0, 0.0], &extreme));
    assert!(point_in_polygon([1e308, 0.0], &extreme));
    assert!(!point_in_polygon([1.5e308, 0.0], &extreme));
}

#[test]
fn polygon_centroid_offset_tiny_and_closed_degenerate() {
    // 1. Offset 10x10 L-shaped gate at [1e8, 1e8] avoids catastrophic cancellation.
    let ox = 1e8;
    let oy = 1e8;
    let offset_l = [
        [ox, oy],
        [ox + 10.0, oy],
        [ox + 10.0, oy + 2.0],
        [ox + 2.0, oy + 2.0],
        [ox + 2.0, oy + 10.0],
        [ox, oy + 10.0],
    ];
    let c = polygon_centroid(&offset_l).expect("centroid exists");
    let expected = 29.0 / 9.0;
    assert!(
        ((c[0] - ox) - expected).abs() < 1e-6,
        "offset centroid x lost precision: got {}, expected {}",
        c[0] - ox,
        expected
    );
    assert!(
        ((c[1] - oy) - expected).abs() < 1e-6,
        "offset centroid y lost precision: got {}, expected {}",
        c[1] - oy,
        expected
    );

    // 2. Small L-shaped polygon (side 1e-8) uses true shoelace area centroid, not vertex mean.
    let s = 1e-9;
    let tiny_l = [
        [0.0, 0.0],
        [10.0 * s, 0.0],
        [10.0 * s, 2.0 * s],
        [2.0 * s, 2.0 * s],
        [2.0 * s, 10.0 * s],
        [0.0, 10.0 * s],
    ];
    let ct = polygon_centroid(&tiny_l).expect("tiny centroid exists");
    assert!(
        (ct[0] - expected * s).abs() < 1e-18,
        "tiny polygon fell back to vertex mean: got {}, expected {}",
        ct[0],
        expected * s
    );

    // 3. Explicitly closed degenerate collinear polygon does not double-count closing vertex.
    let closed_line = [[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [0.0, 0.0]];
    let cl = polygon_centroid(&closed_line).expect("degenerate centroid exists");
    assert!((cl[0] - 2.0).abs() < 1e-12, "got {}", cl[0]);
    assert!(cl[1].abs() < 1e-12, "got {}", cl[1]);
}

#[test]
fn oncoprint_sort_bounds_safety_cooccurring_bitmask_and_cna_stacking() {
    // 1. Out-of-bounds gene_order and ragged rows never panic.
    let ragged = vec![
        vec![vec![AlterationKind::Missense], vec![]],
        vec![vec![AlterationKind::Amplification]],
    ];
    let order = sort_oncoprint_samples(&ragged, &[0, 99, 1, 5], 4);
    assert_eq!(order.len(), 4);
    let mut sorted_check = order.clone();
    sorted_check.sort_unstable();
    assert_eq!(sorted_check, vec![0, 1, 2, 3]);
    assert_eq!(order[0], 0); // Sample 0 altered in both gene 0 and gene 1.

    // 2. Secondary sort groups co-occurring alteration combinations by full bitmask.
    let cooccur = vec![vec![
        vec![AlterationKind::Amplification],
        vec![AlterationKind::Amplification, AlterationKind::Missense],
        vec![AlterationKind::Amplification, AlterationKind::Truncating],
        vec![AlterationKind::Amplification],
        vec![AlterationKind::Amplification, AlterationKind::Truncating],
    ]];
    let co_order = sort_oncoprint_samples(&cooccur, &[0], 5);
    // [Amp+Trunc] (2, 4) > [Amp+Missense] (1) > [Amp] (0, 3).
    assert_eq!(co_order, vec![2, 4, 1, 0, 3]);

    // 3. CNA sub-rect stacking order is priority-sorted regardless of input Vec order.
    let (mut ax_a, theme) = fresh_axes();
    let (mut ax_b, _) = fresh_axes();
    let mat_a = vec![vec![vec![
        AlterationKind::Amplification,
        AlterationKind::DeepDeletion,
    ]]];
    let mat_b = vec![vec![vec![
        AlterationKind::DeepDeletion,
        AlterationKind::Amplification,
    ]]];
    apply_oncoprint(
        &mut ax_a,
        &["MYC"],
        &["S0"],
        &mat_a,
        &OncoPrintConfig::default(),
        &theme,
    )
    .unwrap();
    apply_oncoprint(
        &mut ax_b,
        &["MYC"],
        &["S0"],
        &mat_b,
        &OncoPrintConfig::default(),
        &theme,
    )
    .unwrap();
    assert_eq!(ax_a.patches, ax_b.patches);
}

// -----------------------------------------------------------------------
// Point-in-polygon tests
// -----------------------------------------------------------------------

#[test]
fn point_in_polygon_convex_concave_boundary_and_edge_cases() {
    // Convex square [0, 2] x [0, 2].
    let square = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]];
    assert!(point_in_polygon([1.0, 1.0], &square));
    assert!(point_in_polygon([0.0, 0.0], &square)); // vertex
    assert!(point_in_polygon([1.0, 0.0], &square)); // bottom edge
    assert!(point_in_polygon([2.0, 1.5], &square)); // right edge
    assert!(!point_in_polygon([-0.01, 1.0], &square));
    assert!(!point_in_polygon([2.01, 1.0], &square));
    assert!(!point_in_polygon([f64::NAN, 1.0], &square));

    // Concave L-shape: [0,3]x[0,3] minus top-right [1,3]x[1,3].
    let l_shape = [
        [0.0, 0.0],
        [3.0, 0.0],
        [3.0, 1.0],
        [1.0, 1.0],
        [1.0, 3.0],
        [0.0, 3.0],
    ];
    assert!(point_in_polygon([0.5, 0.5], &l_shape));
    assert!(point_in_polygon([2.5, 0.5], &l_shape));
    assert!(point_in_polygon([0.5, 2.5], &l_shape));
    assert!(!point_in_polygon([2.0, 2.0], &l_shape)); // inside concave cutout
    assert!(point_in_polygon([1.0, 1.0], &l_shape)); // inner reflex corner

    // Degenerate / invalid polygons never panic.
    assert!(!point_in_polygon([0.0, 0.0], &[]));
    assert!(!point_in_polygon([0.0, 0.0], &[[0.0, 0.0], [1.0, 1.0]]));
    assert!(!point_in_polygon(
        [0.5, 0.5],
        &[[0.0, 0.0], [f64::NAN, 0.0], [0.0, 1.0]]
    ));
}

// -----------------------------------------------------------------------
// 1. Waterfall plot tests
// -----------------------------------------------------------------------

#[test]
fn waterfall_sorts_colors_and_emits_recist_thresholds() {
    let (mut ax, theme) = fresh_axes();
    let entries = vec![
        WaterfallEntry::new("P01", -100.0),
        WaterfallEntry::new("P02", 42.0),
        WaterfallEntry::new("P03", -45.0),
        WaterfallEntry::new("P04", 5.0),
        WaterfallEntry::new("P05", f64::NAN), // gracefully skipped
        WaterfallEntry::new("P06", -15.0).with_response(RecistResponse::ProgressiveDisease),
    ];

    let layout = apply_waterfall(&mut ax, &entries, &WaterfallConfig::default(), &theme)
        .expect("waterfall succeeds");

    // Descending order: P02 (+42), P04 (+5), P06 (-15), P03 (-45), P01 (-100).
    assert_eq!(layout.sorted_indices, vec![1, 3, 5, 2, 0]);
    assert_eq!(layout.cr_count, 1);
    assert_eq!(layout.pr_count, 1);
    assert_eq!(layout.sd_count, 1);
    assert_eq!(layout.pd_count, 2);
    assert!((layout.orr_pct - 40.0).abs() < 1e-9);
    assert!((layout.dcr_pct - 60.0).abs() < 1e-9);

    // 4 bar series (CR/PR/SD/PD) + 3 HLines (0%, +20%, -30%) + 2 threshold annotations.
    assert_eq!(ax.series.len(), 4);
    let hline_ys: Vec<f64> = ax
        .patches
        .iter()
        .filter_map(|p| match p {
            PatchSpec::HLine { y, .. } => Some(*y),
            _ => None,
        })
        .collect();
    assert!(hline_ys.contains(&0.0));
    assert!(hline_ys.contains(&20.0));
    assert!(hline_ys.contains(&-30.0));
    assert_eq!(ax.annotations.len(), 2);
}

// -----------------------------------------------------------------------
// 2. Swimmer plot tests
// -----------------------------------------------------------------------

#[test]
fn swimmer_sorts_emits_ongoing_arrows_and_milestones() {
    let (mut ax, theme) = fresh_axes();
    let patients = vec![
        SwimmerPatient::new("PT-01", 14.5)
            .with_cohort("Arm A")
            .with_ongoing(true)
            .with_event(3.2, SwimmerEventKind::ResponseOnset)
            .with_event(9.0, SwimmerEventKind::CompleteResponse),
        SwimmerPatient::new("PT-02", 6.0)
            .with_cohort("Arm B")
            .with_event(5.5, SwimmerEventKind::Progression),
        SwimmerPatient::new("PT-03", 21.0)
            .with_cohort("Arm A")
            .with_ongoing(true)
            .with_event(4.0, SwimmerEventKind::ResponseOnset),
        SwimmerPatient::new("PT-BAD", -3.0), // gracefully skipped
    ];

    let layout = apply_swimmer(&mut ax, &patients, &SwimmerConfig::default(), &theme)
        .expect("swimmer succeeds");

    // Ascending y so longest bar (PT-03, 21.0) is on top lane.
    assert_eq!(layout.sorted_indices, vec![1, 0, 2]);
    assert_eq!(layout.cohorts, vec!["Arm B", "Arm A"]);
    assert_eq!(layout.ongoing_count, 2);
    assert!((layout.max_end_time - 21.0).abs() < 1e-12);

    let arrows = ax
        .patches
        .iter()
        .filter(|p| matches!(p, PatchSpec::Arrow { .. }))
        .count();
    assert_eq!(arrows, 2);

    let bar_series = ax
        .series
        .iter()
        .filter(|s| {
            matches!(
                s,
                SeriesSpec::Bar {
                    horizontal: true,
                    ..
                }
            )
        })
        .count();
    assert_eq!(bar_series, 2);

    let scatter_series = ax
        .series
        .iter()
        .filter(|s| matches!(s, SeriesSpec::Scatter { .. }))
        .count();
    assert_eq!(scatter_series, 3); // ResponseOnset, CompleteResponse, Progression
}

// -----------------------------------------------------------------------
// 3. OncoPrint / Comut tests
// -----------------------------------------------------------------------

#[test]
fn oncoprint_memosort_layered_glyphs_and_frequency_labels() {
    let (mut ax, theme) = fresh_axes();
    let genes = ["KRAS", "TP53", "EGFR"];
    let samples = ["S0", "S1", "S2", "S3", "S4"];

    // TP53 altered in 4/5 (80%), EGFR in 2/5 (40%), KRAS in 1/5 (20%).
    // S2 has BOTH Amplification + Missense in TP53 -> layered CNA + SNV glyphs!
    let alterations = vec![
        // KRAS (1/5): S4
        vec![
            vec![],
            vec![],
            vec![],
            vec![],
            vec![AlterationKind::Missense],
        ],
        // TP53 (4/5): S0, S1, S2, S3
        vec![
            vec![AlterationKind::Truncating],
            vec![AlterationKind::DeepDeletion],
            vec![AlterationKind::Amplification, AlterationKind::Missense],
            vec![AlterationKind::Splice],
            vec![],
        ],
        // EGFR (2/5): S1, S4
        vec![
            vec![],
            vec![AlterationKind::Amplification],
            vec![],
            vec![],
            vec![AlterationKind::Amplification],
        ],
    ];

    let layout = apply_oncoprint(
        &mut ax,
        &genes,
        &samples,
        &alterations,
        &OncoPrintConfig::default(),
        &theme,
    )
    .expect("oncoprint succeeds");

    // Gene order by descending frequency: TP53 (1), EGFR (2), KRAS (0).
    assert_eq!(layout.gene_order, vec![1, 2, 0]);
    assert!((layout.gene_frequencies[0] - 0.8).abs() < 1e-12);
    assert!((layout.gene_frequencies[1] - 0.4).abs() < 1e-12);
    assert!((layout.gene_frequencies[2] - 0.2).abs() < 1e-12);

    // MemoSort mutual exclusivity:
    // S1 has TP53+EGFR -> must come first;
    // then S2 (TP53 amp > trunc > splice), S0 (TP53 trunc), S3 (TP53 splice);
    // finally S4 (no TP53, has EGFR+KRAS).
    assert_eq!(layout.sample_order, vec![1, 2, 0, 3, 4]);
    assert!((layout.altered_sample_fraction - 1.0).abs() < 1e-12);

    // 15 background tiles + 8 alteration rects (including both amp + missense in TP53/S2).
    let rect_count = ax
        .patches
        .iter()
        .filter(|p| matches!(p, PatchSpec::Rect { .. }))
        .count();
    assert_eq!(rect_count, 15 + 8);

    // Right-side frequency labels: "80%", "40%", "20%".
    let ann_texts: Vec<&str> = ax.annotations.iter().map(|a| a.text.as_str()).collect();
    assert_eq!(ann_texts, vec!["80%", "40%", "20%"]);
}

#[test]
fn oncoprint_memosort_handles_many_genes_without_overflow() {
    // 70 genes (> 64 bits) to verify exact lexicographic memoSort never overflows.
    let n_genes = 70;
    let n_samples = 4;
    let mut mat = vec![vec![Vec::new(); n_samples]; n_genes];
    mat[69][2].push(AlterationKind::Missense);
    mat[0][3].push(AlterationKind::Amplification);
    let gene_order: Vec<usize> = (0..n_genes).collect();
    let sample_order = sort_oncoprint_samples(&mat, &gene_order, n_samples);
    assert_eq!(sample_order[0], 3);
    assert_eq!(sample_order[1], 2);
}

// -----------------------------------------------------------------------
// 4. Ramachandran plot tests
// -----------------------------------------------------------------------

#[test]
fn ramachandran_classifies_regions_and_emits_polygons_and_crosshairs() {
    let (mut ax, theme) = fresh_axes();
    let residues = vec![
        RamachandranResidue::new(-63.0, -43.0),  // alpha_R favored
        RamachandranResidue::new(-139.0, 135.0), // beta favored
        RamachandranResidue::new(57.0, 47.0),    // alpha_L favored
        RamachandranResidue::new(-140.0, 40.0),  // allowed bridge
        RamachandranResidue::new(120.0, -120.0).with_label("GLY 88"), // outlier
        RamachandranResidue::new(f64::NAN, 10.0), // skipped
    ];

    let layout = apply_ramachandran(&mut ax, &residues, &RamachandranConfig::default(), &theme)
        .expect("ramachandran succeeds");

    assert_eq!(layout.favored_count, 3);
    assert_eq!(layout.allowed_count, 1);
    assert_eq!(layout.outlier_count, 1);
    assert_eq!(layout.total_valid, 5);
    assert_eq!(layout.classifications[0], Some(RamachandranClass::Favored));
    assert_eq!(layout.classifications[3], Some(RamachandranClass::Allowed));
    assert_eq!(layout.classifications[4], Some(RamachandranClass::Outlier));
    assert_eq!(layout.classifications[5], None);

    assert_eq!(ax.config.xlim, Some((-180.0, 180.0)));
    assert_eq!(ax.config.ylim, Some((-180.0, 180.0)));
    assert_eq!(ax.config.aspect, Some(1.0));

    // 4 allowed + 3 favored polygons + 2 crosshairs (phi=0, psi=0).
    let poly_count = ax
        .patches
        .iter()
        .filter(|p| matches!(p, PatchSpec::Polygon { .. }))
        .count();
    assert_eq!(poly_count, 7);
    assert!(
        ax.patches
            .iter()
            .any(|p| matches!(p, PatchSpec::VLine { x, .. } if *x == 0.0))
    );
    assert!(
        ax.patches
            .iter()
            .any(|p| matches!(p, PatchSpec::HLine { y, .. } if *y == 0.0))
    );
    assert_eq!(ax.series.len(), 3); // Favored, Allowed, Outlier scatter series
}

// -----------------------------------------------------------------------
// 5. Circos ideogram tests
// -----------------------------------------------------------------------

#[test]
fn circos_emits_ideograms_tracks_and_bezier_ribbons() {
    let (mut ax, theme) = fresh_axes();
    let chroms = vec![
        ChromosomeSpec::new("chr1", 250_000_000.0).with_bands(vec![Cytoband {
            start: 50_000_000.0,
            end: 110_000_000.0,
            name: Some("p21".to_string()),
            color: None,
        }]),
        ChromosomeSpec::new("chr2", 240_000_000.0),
        ChromosomeSpec::new("chr3", 198_000_000.0),
    ];

    let scatter_track = CircosTrackSpec::new(
        CircosTrackKind::Scatter,
        0.76,
        0.86,
        vec![
            CircosTrackPoint::new(0, 40_000_000.0, 0.2),
            CircosTrackPoint::new(0, 160_000_000.0, 0.85),
            CircosTrackPoint::new(1, 100_000_000.0, 0.5),
            CircosTrackPoint::new(2, 90_000_000.0, 0.95),
        ],
    );
    let bar_track = CircosTrackSpec::new(
        CircosTrackKind::Bar,
        0.62,
        0.72,
        vec![
            CircosTrackPoint::new(0, 80_000_000.0, 1.0),
            CircosTrackPoint::new(1, 140_000_000.0, 2.5),
            CircosTrackPoint::new(2, 120_000_000.0, 1.8),
        ],
    );
    let ribbons = vec![
        SyntenyRibbon::new(
            0,
            20_000_000.0,
            60_000_000.0,
            1,
            100_000_000.0,
            150_000_000.0,
        ),
        SyntenyRibbon {
            inverted: true,
            ..SyntenyRibbon::new(
                1,
                30_000_000.0,
                70_000_000.0,
                2,
                50_000_000.0,
                110_000_000.0,
            )
        },
    ];

    let layout = apply_circos_ideogram(
        &mut ax,
        &chroms,
        &[scatter_track, bar_track],
        &ribbons,
        &CircosConfig::default(),
        &theme,
    )
    .expect("circos succeeds");

    assert_eq!(layout.arcs.len(), 3);
    assert_eq!(layout.ribbon_count, 2);
    assert!(layout.track_point_count >= 6);
    assert_eq!(ax.config.aspect, Some(1.0));
    assert!(ax.annotations.iter().any(|a| a.text == "chr1"));
    assert!(ax.annotations.iter().any(|a| a.text == "chr2"));
    assert!(ax.annotations.iter().any(|a| a.text == "chr3"));

    // Verify ribbon polygons + ideogram arcs + cytoband + radial bars exist.
    let poly_count = ax
        .patches
        .iter()
        .filter(|p| matches!(p, PatchSpec::Polygon { .. }))
        .count();
    assert!(poly_count >= 2 + 3 + 1 + 2);
}

// -----------------------------------------------------------------------
// 6. Cytometry gate tests
// -----------------------------------------------------------------------

#[test]
fn cytometry_gate_counts_logicle_events_and_annotates_centroid() {
    let (mut ax, theme) = fresh_axes();
    let params = LogicleParams::default();

    // 4 events: 2 inside gate (high CD4, low CD8), 2 outside, plus 1 NaN.
    let raw_x = [50_000.0, 80_000.0, 10.0, -50.0, f64::NAN];
    let raw_y = [50.0, 120.0, 40_000.0, 80_000.0, 100.0];

    // Gate polygon defined in raw coordinates and transformed with logicle.
    let gate_raw = [
        [10_000.0, -200.0],
        [200_000.0, -200.0],
        [200_000.0, 1_000.0],
        [10_000.0, 1_000.0],
    ];

    let cfg = CytometryGateConfig {
        gate_name: Some("CD4+".to_string()),
        x_logicle: Some(params),
        y_logicle: Some(params),
        transform_gate_vertices: true,
        show_counts: true,
        ..CytometryGateConfig::default()
    };

    let res = apply_cytometry_gate(&mut ax, &raw_x, &raw_y, &gate_raw, &cfg, &theme)
        .expect("cytometry gate succeeds");

    assert_eq!(res.total_events, 4);
    assert_eq!(res.gated_events, 2);
    assert!((res.gated_pct - 50.0).abs() < 1e-9);
    assert_eq!(res.inside_mask, vec![true, true, false, false, false]);

    // Gate polygon patch + closed border line + centroid annotation with "50.0%".
    assert!(
        ax.patches
            .iter()
            .any(|p| matches!(p, PatchSpec::Polygon { .. }))
    );
    assert!(
        ax.series
            .iter()
            .any(|s| matches!(s, SeriesSpec::Line { .. }))
    );
    assert_eq!(ax.annotations.len(), 1);
    assert!(ax.annotations[0].text.contains("CD4+"));
    assert!(ax.annotations[0].text.contains("50.0%"));
    assert!(ax.annotations[0].text.contains("2/4"));
    assert!(ax.config.xticks.is_some());
    assert!(ax.config.yticks.is_some());
}

#[test]
fn all_emitters_handle_empty_inputs_gracefully() {
    let theme = Theme::ultraplot();

    let (mut ax1, _) = fresh_axes();
    let w = apply_waterfall(&mut ax1, &[], &WaterfallConfig::default(), &theme).unwrap();
    assert!(w.sorted_indices.is_empty());

    let (mut ax2, _) = fresh_axes();
    let s = apply_swimmer(&mut ax2, &[], &SwimmerConfig::default(), &theme).unwrap();
    assert!(s.sorted_indices.is_empty());

    let (mut ax3, _) = fresh_axes();
    let o = apply_oncoprint(&mut ax3, &[], &[], &[], &OncoPrintConfig::default(), &theme).unwrap();
    assert!(o.gene_order.is_empty());

    let (mut ax4, _) = fresh_axes();
    let r = apply_ramachandran(&mut ax4, &[], &RamachandranConfig::default(), &theme).unwrap();
    assert_eq!(r.total_valid, 0);

    let (mut ax5, _) = fresh_axes();
    let c =
        apply_circos_ideogram(&mut ax5, &[], &[], &[], &CircosConfig::default(), &theme).unwrap();
    assert!(c.arcs.is_empty());

    let (mut ax6, _) = fresh_axes();
    let gate = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]];
    let g = apply_cytometry_gate(
        &mut ax6,
        &[],
        &[],
        &gate,
        &CytometryGateConfig::default(),
        &theme,
    )
    .unwrap();
    assert_eq!(g.total_events, 0);
    assert_eq!(g.gated_events, 0);
    assert_eq!(g.gated_pct, 0.0);
}
