use super::*;
use crate::spec::GridCell;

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
fn manhattan_layout_clamping_thresholds_and_lead_labels() {
    let theme = Theme::ultraplot();
    let mut ax = test_axes();

    let chroms = ["chr2", "chr1", "chr1", "chr1", "chrX", "chr10", "chr1"];
    let positions = [1_000.0, 100.0, 200.0, 300.0, 500.0, 800.0, f64::NAN];
    let pvalues = [1e-9, 0.5, 0.0, 1e-6, 1e-12, 0.2, 1e-8];
    let labels = ["rs2", "rs1a", "rs_zero", "rs1b", "rsX", "rs10", "rs_nan"];

    let cfg = ManhattanConfig {
        max_neg_log10_p: Some(40.0),
        ..Default::default()
    };

    apply_manhattan(
        &mut ax,
        &chroms,
        &positions,
        &pvalues,
        Some(&labels),
        &cfg,
        &theme,
    )
    .unwrap();
    assert!(ax.validate().is_ok());

    // Natural chromosome sort order: chr1, chr2, chr10, chrX.
    let xticklabels = ax.config.xticklabels.as_ref().unwrap();
    assert_eq!(xticklabels, &["chr1", "chr2", "chr10", "chrX"]);

    // Tick centers strictly increase with inter-chromosome gaps.
    let xticks = ax.config.xticks.as_ref().unwrap();
    assert_eq!(xticks.len(), 4);
    assert!(xticks.windows(2).all(|w| w[1] > w[0]));

    // Genome-wide (5e-8) and suggestive (1e-5) dashed HLines present.
    let hlines: Vec<f64> = ax
        .patches
        .iter()
        .filter_map(|p| match p {
            PatchSpec::HLine { y, linestyle, .. } if *linestyle == LineStyle::Dashed => Some(*y),
            _ => None,
        })
        .collect();
    assert_eq!(hlines.len(), 2);
    assert!((hlines[0] - (-5e-8_f64.log10())).abs() < 1e-9);
    assert!((hlines[1] - 5.0).abs() < 1e-9);

    // Zero p-value was clamped finitely to max_neg_log10_p (40.0) without inf/NaN.
    let sig_series = ax
        .series
        .iter()
        .find(|s| s.label() == Some("Genome-wide significant"))
        .unwrap();
    if let SeriesSpec::Scatter { y, .. } = sig_series {
        assert!(y.iter().all(|v| v.is_finite()));
        assert!(y.iter().any(|&v| (v - 40.0).abs() < 1e-9));
    } else {
        panic!("expected Scatter series");
    }

    // Significant lead SNPs auto-annotated.
    let ann_texts: Vec<&str> = ax.annotations.iter().map(|a| a.text.as_str()).collect();
    assert!(ann_texts.contains(&"rs_zero"));
    assert!(ann_texts.contains(&"rsX"));
    assert!(ann_texts.contains(&"rs2"));
    assert!(!ann_texts.contains(&"rs_nan"));
}

#[test]
fn miami_mirrors_trait_b_downward_on_shared_chromosomes() {
    let theme = Theme::ultraplot();
    let mut ax = test_axes();

    let c_top = ["1", "1", "2"];
    let p_top = [100.0, 500.0, 200.0];
    let pv_top = [1e-10, 0.05, 1e-4];
    let l_top = ["SNP_A1", "SNP_A2", "SNP_A3"];

    let c_bot = ["1", "2", "3"];
    let p_bot = [300.0, 600.0, 150.0];
    let pv_bot = [1e-12, 0.2, 1e-9];
    let l_bot = ["SNP_B1", "SNP_B2", "SNP_B3"];

    let cfg = MiamiConfig {
        top_label: Some("Trait A".to_string()),
        bottom_label: Some("Trait B".to_string()),
        ..Default::default()
    };

    apply_miami(
        &mut ax,
        &c_top,
        &p_top,
        &pv_top,
        Some(&l_top),
        &c_bot,
        &p_bot,
        &pv_bot,
        Some(&l_bot),
        &cfg,
        &theme,
    )
    .unwrap();
    assert!(ax.validate().is_ok());

    // Union of chromosomes: 1, 2, 3.
    assert_eq!(
        ax.config.xticklabels.as_deref(),
        Some(&["1".to_string(), "2".to_string(), "3".to_string()][..])
    );

    // Both positive (Trait A) and negative (Trait B) y values exist.
    let mut has_pos = false;
    let mut has_neg = false;
    for s in &ax.series {
        if let SeriesSpec::Scatter { y, .. } = s {
            for &v in y {
                if v > 0.0 {
                    has_pos = true;
                }
                if v < 0.0 {
                    has_neg = true;
                }
            }
        }
    }
    assert!(has_pos && has_neg);

    // Baseline at y = 0 plus mirrored threshold lines.
    assert!(ax.patches.iter().any(|p| matches!(
        p,
        PatchSpec::HLine { y, linestyle: LineStyle::Solid, .. } if y.abs() < 1e-12
    )));

    // Y-tick labels are non-negative magnitudes.
    let ylbls = ax.config.yticklabels.as_ref().unwrap();
    assert!(ylbls.iter().all(|s| !s.starts_with('-')));
}

#[test]
fn scrna_dotplot_emits_sized_colormapped_grid_and_handles_nan() {
    let theme = Theme::ultraplot();
    let mut ax = test_axes();

    let groups = ["T cells", "B cells", "Monocytes"];
    let genes = ["CD3D", "MS4A1", "LYZ", "NKG7"];
    let pct = [
        92.0,
        2.0,
        5.0,
        40.0, // T cells
        1.0,
        95.0,
        3.0,
        f64::NAN, // B cells (with NaN)
        4.0,
        1.0,
        98.0,
        10.0, // Monocytes
    ];
    let expr = [
        2.8, 0.1, 0.2, 1.1, // T cells
        0.0, 3.1, 0.1, 0.5, // B cells
        0.2, 0.0, 3.5, 0.3, // Monocytes
    ];

    let cfg = ScRnaDotPlotConfig {
        color_norm: ColorNorm::TwoSlope { vcenter: 1.5 },
        ..Default::default()
    };

    apply_scrna_dotplot(&mut ax, &groups, &genes, &pct, &expr, &cfg, &theme).unwrap();
    assert!(ax.validate().is_ok());
    assert_eq!(ax.config.color_norm, ColorNorm::TwoSlope { vcenter: 1.5 });
    assert_eq!(
        ax.config.xticklabels.as_deref(),
        Some(
            &[
                "CD3D".to_string(),
                "MS4A1".to_string(),
                "LYZ".to_string(),
                "NKG7".to_string()
            ][..]
        )
    );
    // Group 0 ("T cells") sits at top row y = 2 -> reversed yticklabels.
    assert_eq!(
        ax.config.yticklabels.as_deref(),
        Some(
            &[
                "Monocytes".to_string(),
                "B cells".to_string(),
                "T cells".to_string()
            ][..]
        )
    );

    // 11 valid dots (1 NaN skipped), sizes monotonically track pct_expressed.
    assert_eq!(ax.series.len(), 1);
    if let SeriesSpec::Scatter {
        x,
        y,
        sizes,
        c_values,
        colormap,
        ..
    } = &ax.series[0]
    {
        assert_eq!(x.len(), 11);
        assert_eq!(y.len(), 11);
        assert_eq!(sizes.len(), 11);
        assert_eq!(c_values.as_ref().unwrap().len(), 11);
        assert_eq!(colormap.as_deref(), Some("Reds"));
        // T cells CD3D (92%) > T cells MS4A1 (2%).
        assert!(sizes[0] > sizes[1]);
    } else {
        panic!("expected Scatter series");
    }
}

#[test]
fn upset_exact_intersections_sorting_and_synchronized_panels() {
    let theme = Theme::ultraplot();
    let set_names = ["RNA-seq", "ATAC-seq", "ChIP-seq"];
    // Exclusive memberships:
    // mask 0b001 (RNA only): 4
    // mask 0b011 (RNA & ATAC): 6
    // mask 0b111 (all three): 2
    // mask 0b100 (ChIP only): 3
    // mask 0b000 (none): 1 (excluded by min_degree = 1)
    let masks = [
        0b001, 0b001, 0b001, 0b001, 0b011, 0b011, 0b011, 0b011, 0b011, 0b011, 0b111, 0b111, 0b100,
        0b100, 0b100, 0b000,
    ];

    let cfg = UpSetConfig::default();
    let data = compute_upset_intersections(&set_names, &masks, &cfg).unwrap();

    // Set sizes: RNA = 4+6+2 = 12, ATAC = 6+2 = 8, ChIP = 2+3 = 5.
    assert_eq!(data.set_sizes, vec![12, 8, 5]);
    // Sorted by frequency descending: 6 (0b011), 4 (0b001), 3 (0b100), 2 (0b111).
    let counts: Vec<(u64, usize)> = data
        .intersections
        .iter()
        .map(|i| (i.mask, i.count))
        .collect();
    assert_eq!(counts, vec![(0b011, 6), (0b001, 4), (0b100, 3), (0b111, 2)]);

    // Sort by degree ascending: deg 1 (4, 3), deg 2 (6), deg 3 (2).
    let cfg_deg = UpSetConfig {
        sort_by: UpSetSortBy::Degree,
        ..Default::default()
    };
    let data_deg = compute_upset_intersections(&set_names, &masks, &cfg_deg).unwrap();
    let degs: Vec<usize> = data_deg.intersections.iter().map(|i| i.degree).collect();
    assert_eq!(degs, vec![1, 1, 2, 3]);

    // Also test from_sets convenience constructor with duplicates.
    let s0 = ["g1", "g2", "g3", "g1"];
    let s1 = ["g2", "g3", "g4"];
    let s2 = ["g3", "g5"];
    let from_sets =
        compute_upset_from_sets(&set_names, &[&s0[..], &s1[..], &s2[..]], &cfg).unwrap();
    assert_eq!(from_sets.set_sizes, vec![3, 3, 2]);
    assert_eq!(
        from_sets
            .intersections
            .iter()
            .map(|i| i.count)
            .sum::<usize>(),
        5
    );

    // Render all 3 synchronized panels and verify shared axis limits.
    let mut ax_bars = test_axes();
    let mut ax_mat = test_axes();
    let mut ax_sizes = test_axes();
    apply_upset_bars(&mut ax_bars, &data, &cfg, &theme).unwrap();
    apply_upset_matrix(&mut ax_mat, &data, &cfg, &theme).unwrap();
    apply_upset_set_sizes(&mut ax_sizes, &data, &cfg, &theme).unwrap();

    assert!(ax_bars.validate().is_ok());
    assert!(ax_mat.validate().is_ok());
    assert!(ax_sizes.validate().is_ok());

    // Top bars and matrix share exact xlim; matrix and left set-sizes share exact ylim.
    assert_eq!(ax_bars.config.xlim, ax_mat.config.xlim);
    assert_eq!(ax_mat.config.ylim, ax_sizes.config.ylim);
    // Alternating row shading HSpan patches exist on matrix.
    assert!(
        ax_mat
            .patches
            .iter()
            .any(|p| matches!(p, PatchSpec::HSpan { .. }))
    );
    // Connector lines emitted for multi-set intersections (0b011 and 0b111 => 2 lines).
    let connector_lines = ax_mat
        .series
        .iter()
        .filter(|s| matches!(s, SeriesSpec::Line { .. }))
        .count();
    assert_eq!(connector_lines, 2);
}

#[test]
fn gene_track_emits_cds_utr_chevrons_coverage_and_parabolic_junctions() {
    let theme = Theme::ultraplot();
    let mut ax = test_axes();

    let gene = GeneModel {
        name: "BRCA1".to_string(),
        strand: Strand::Plus,
        exons: vec![
            Exon::utr(100.0, 200.0),
            Exon::cds(200.0, 450.0),
            Exon::cds(900.0, 1200.0),
            Exon::cds(1600.0, 1850.0),
            Exon::utr(1850.0, 2000.0),
        ],
    };
    let cov = CoverageTrack {
        positions: vec![
            100.0, 300.0, 450.0, 650.0, 900.0, 1100.0, 1400.0, 1750.0, 2000.0,
        ],
        depth: vec![15.0, 82.0, 75.0, 2.0, 70.0, 95.0, 1.0, 60.0, 10.0],
    };
    let junctions = vec![
        SpliceJunction::new(450.0, 900.0, 48),
        SpliceJunction::new(1200.0, 1600.0, 32),
        SpliceJunction::new(450.0, 1600.0, 7),
    ];

    let cfg = GeneTrackConfig::default();
    apply_gene_track(&mut ax, &gene, Some(&cov), &junctions, &cfg, &theme).unwrap();
    assert!(ax.validate().is_ok());

    // 5 exon rectangles with CDS strictly thicker than UTR.
    let mut cds_heights = Vec::new();
    let mut utr_heights = Vec::new();
    for p in &ax.patches {
        if let PatchSpec::Rect { width, height, .. } = p {
            if (*width - 100.0).abs() < 1e-6 || (*width - 150.0).abs() < 1e-6 {
                utr_heights.push(*height);
            } else {
                cds_heights.push(*height);
            }
        }
    }
    assert_eq!(cds_heights.len(), 3);
    assert_eq!(utr_heights.len(), 2);
    assert!(cds_heights[0] > utr_heights[0] * 1.5);

    // Coverage FillBetween present.
    assert!(
        ax.series
            .iter()
            .any(|s| matches!(s, SeriesSpec::FillBetween { .. }))
    );

    // Parabolic splice arcs (samples + 1 = 41 points each) + intron line + chevrons.
    let arc_count = ax
        .series
        .iter()
        .filter(|s| matches!(s, SeriesSpec::Line { x, .. } if x.len() == cfg.arc_samples + 1))
        .count();
    assert_eq!(arc_count, 3);

    // Directional chevron 3-point polylines inside the 2 true introns.
    let chevron_count = ax
        .series
        .iter()
        .filter(|s| matches!(s, SeriesSpec::Line { x, .. } if x.len() == 3))
        .count();
    assert!(chevron_count >= 2);

    // Junction count labels and gene name present.
    let texts: Vec<&str> = ax.annotations.iter().map(|a| a.text.as_str()).collect();
    assert!(texts.contains(&"48"));
    assert!(texts.contains(&"32"));
    assert!(texts.contains(&"7"));
    assert!(texts.contains(&"BRCA1 (+)"));
}

#[test]
fn seqlogo_exact_shannon_bits_dna_and_protein_and_glyphs() {
    let theme = Theme::ultraplot();

    // 1. Exact Shannon bits for DNA (K = 4 -> max 2.0 bits):
    // Col 0: pure A ([1, 0, 0, 0]) => R = 2.0 bits, H = 0.0 bits
    // Col 1: uniform ([0.25, 0.25, 0.25, 0.25]) => R = 0.0 bits, H = 2.0 bits
    // Col 2: 50/50 C/G ([0, 0.5, 0.5, 0]) => H = 1.0 bit, R = 1.0 bit (each height 0.5)
    // Col 3: raw counts [10, 30, 0, 60] => A=0.1, C=0.3, T=0.6 stacked ascending
    let dna_pwm = [
        1.0, 0.0, 0.0, 0.0, // pure A
        0.25, 0.25, 0.25, 0.25, // uniform
        0.0, 0.5, 0.5, 0.0, // 50/50 C/G
        10.0, 30.0, 0.0, 60.0, // ascending stack A < C < T
    ];
    let cfg = SeqLogoConfig::default();
    let cols = compute_seqlogo_heights(&dna_pwm, 4, &cfg).unwrap();

    assert!((cols[0].entropy_bits - 0.0).abs() < 1e-12);
    assert!((cols[0].information_bits - 2.0).abs() < 1e-12);
    assert_eq!(cols[0].letters.len(), 1);
    assert_eq!(cols[0].letters[0].symbol, 'A');
    assert!((cols[0].letters[0].height - 2.0).abs() < 1e-12);

    assert!((cols[1].entropy_bits - 2.0).abs() < 1e-12);
    assert!((cols[1].information_bits - 0.0).abs() < 1e-12);
    assert!(cols[1].letters.is_empty());

    assert!((cols[2].entropy_bits - 1.0).abs() < 1e-12);
    assert!((cols[2].information_bits - 1.0).abs() < 1e-12);
    assert_eq!(cols[2].letters.len(), 2);
    assert!((cols[2].letters[0].height - 0.5).abs() < 1e-12);
    assert!((cols[2].letters[1].height - 0.5).abs() < 1e-12);

    // Ascending stack order: A (0.1) < C (0.3) < T (0.6).
    let syms: Vec<char> = cols[3].letters.iter().map(|l| l.symbol).collect();
    assert_eq!(syms, vec!['A', 'C', 'T']);
    assert!(
        cols[3]
            .letters
            .windows(2)
            .all(|w| w[0].height <= w[1].height)
    );
    let sum_h: f64 = cols[3].letters.iter().map(|l| l.height).sum();
    assert!((sum_h - cols[3].information_bits).abs() < 1e-12);

    let mut ax = test_axes();
    apply_seqlogo(&mut ax, &dna_pwm, 4, &cfg, &theme).unwrap();
    assert!(ax.validate().is_ok());
    assert!(
        ax.patches
            .iter()
            .any(|p| matches!(p, PatchSpec::Polygon { .. }))
    );
    assert_eq!(ax.config.xticks.as_deref(), Some(&[1.0, 2.0, 3.0, 4.0][..]));

    // 2. Exact Shannon bits for Protein (K = 20 -> max log2(20) bits).
    let mut prot_pwm = vec![0.0_f64; 40];
    prot_pwm[0] = 1.0; // Pure 'A' at col 0 => log2(20)
    for j in 0..20 {
        prot_pwm[20 + j] = 1.0; // Uniform at col 1 => 0.0
    }
    let prot_cfg = SeqLogoConfig {
        alphabet: SeqAlphabet::Protein,
        ..Default::default()
    };
    let prot_cols = compute_seqlogo_heights(&prot_pwm, 2, &prot_cfg).unwrap();
    assert!((prot_cols[0].information_bits - 20.0_f64.log2()).abs() < 1e-12);
    assert!((prot_cols[1].information_bits - 0.0).abs() < 1e-12);

    // 3. Verify all 21 bio vector glyphs produce valid finite polygons inside [0, 1]^2.
    for &ch in DNA_ALPHABET
        .iter()
        .chain(RNA_ALPHABET.iter())
        .chain(PROTEIN_ALPHABET.iter())
    {
        let polys = glyph_polygons(ch).expect("missing bio glyph");
        assert!(!polys.is_empty());
        for poly in polys {
            assert!(poly.len() >= 3);
            for [x, y] in poly {
                assert!(x.is_finite() && (0.0..=1.0).contains(&x));
                assert!(y.is_finite() && (0.0..=1.0).contains(&y));
            }
        }
    }
}

#[test]
fn graceful_empty_and_nan_inputs_never_panic() {
    let theme = Theme::ultraplot();

    let mut ax1 = test_axes();
    apply_manhattan(
        &mut ax1,
        &[],
        &[],
        &[],
        None,
        &ManhattanConfig::default(),
        &theme,
    )
    .unwrap();

    let mut ax2 = test_axes();
    apply_scrna_dotplot(
        &mut ax2,
        &[],
        &[],
        &[],
        &[],
        &ScRnaDotPlotConfig::default(),
        &theme,
    )
    .unwrap();

    let empty_upset =
        compute_upset_intersections(&["A", "B"], &[], &UpSetConfig::default()).unwrap();
    let mut ax3 = test_axes();
    apply_upset_bars(&mut ax3, &empty_upset, &UpSetConfig::default(), &theme).unwrap();
    apply_upset_matrix(&mut ax3, &empty_upset, &UpSetConfig::default(), &theme).unwrap();
    apply_upset_set_sizes(&mut ax3, &empty_upset, &UpSetConfig::default(), &theme).unwrap();

    let empty_gene = GeneModel {
        name: String::new(),
        strand: Strand::Unstranded,
        exons: vec![Exon::cds(f64::NAN, 10.0)],
    };
    let mut ax4 = test_axes();
    apply_gene_track(
        &mut ax4,
        &empty_gene,
        None,
        &[],
        &GeneTrackConfig::default(),
        &theme,
    )
    .unwrap();

    let mut ax5 = test_axes();
    let nan_pwm = [f64::NAN, -1.0, f64::INFINITY, 0.0];
    apply_seqlogo(&mut ax5, &nan_pwm, 1, &SeqLogoConfig::default(), &theme).unwrap();
}

#[test]
fn manhattan_excludes_invalid_pvalue_chroms_and_outlier_positions() {
    let theme = Theme::ultraplot();
    let mut ax = test_axes();

    let chroms = [
        "chr1", "chr1", "chr1", "chr1", "chr1", "chr2", "chr2", "chr2", "chr3",
    ];
    let positions = [100.0, 200.0, 1e9, 2e9, 3e9, 50.0, 100.0, 150.0, 500.0];
    let pvalues = [
        1e-4,
        0.2,
        f64::NAN,
        -0.1,
        1.5,
        f64::NAN,
        f64::INFINITY,
        1.2,
        0.01,
    ];

    apply_manhattan(
        &mut ax,
        &chroms,
        &positions,
        &pvalues,
        None,
        &ManhattanConfig::default(),
        &theme,
    )
    .unwrap();
    assert!(ax.validate().is_ok());

    // chr2 has only invalid p-values, so it must not appear on the x-axis.
    assert_eq!(
        ax.config.xticklabels.as_deref(),
        Some(&["chr1".to_string(), "chr3".to_string()][..])
    );
    // Outlier positions on skipped chr1 rows must not stretch xlim anywhere near 1e9.
    let (x_lo, x_hi) = ax.config.xlim.unwrap();
    assert!(x_lo.is_finite() && x_hi.is_finite());
    assert!(
        x_hi - x_lo < 10_000.0,
        "span stretched by skipped rows: {x_lo}..{x_hi}"
    );

    // Total plotted points == 3 (chr1: 1e-4, 0.2; chr3: 0.01).
    let n_pts: usize = ax
        .series
        .iter()
        .map(|s| match s {
            SeriesSpec::Scatter { x, .. } => x.len(),
            _ => 0,
        })
        .sum();
    assert_eq!(n_pts, 3);

    // All-invalid p-values should leave axes clean with no regions/ticks.
    let mut ax_empty = test_axes();
    apply_manhattan(
        &mut ax_empty,
        &["chr1", "chr2"],
        &[100.0, 200.0],
        &[f64::NAN, 1.5],
        None,
        &ManhattanConfig::default(),
        &theme,
    )
    .unwrap();
    assert!(ax_empty.series.is_empty());
    assert!(ax_empty.config.xticks.is_none());
}

#[test]
fn miami_filters_invalid_pvalues_per_trait_without_stretching_spans() {
    let theme = Theme::ultraplot();
    let mut ax = test_axes();

    // Top: chr1 valid + huge outlier with p > 1.0; chr2 invalid; chr3 invalid.
    let c_top = ["chr1", "chr1", "chr2", "chr3"];
    let pos_top = [100.0, 1e9, 500.0, 200.0];
    let p_top = [1e-5, 1.5, f64::NAN, -0.1];

    // Bottom: chr2 valid; chr3 invalid.
    let c_bot = ["chr2", "chr3"];
    let pos_bot = [600.0, 250.0];
    let p_bot = [1e-9, f64::INFINITY];

    apply_miami(
        &mut ax,
        &c_top,
        &pos_top,
        &p_top,
        None,
        &c_bot,
        &pos_bot,
        &p_bot,
        None,
        &MiamiConfig::default(),
        &theme,
    )
    .unwrap();
    assert!(ax.validate().is_ok());

    // chr1 (valid in top) and chr2 (valid in bottom) remain; chr3 (invalid in both) is dropped.
    assert_eq!(
        ax.config.xticklabels.as_deref(),
        Some(&["chr1".to_string(), "chr2".to_string()][..])
    );
    let (x_lo, x_hi) = ax.config.xlim.unwrap();
    assert!(
        x_hi - x_lo < 10_000.0,
        "span stretched by skipped row: {x_lo}..{x_hi}"
    );
}

#[test]
fn manhattan_and_miami_reject_invalid_config_fields() {
    let theme = Theme::ultraplot();
    let c = ["chr1"];
    let pos = [100.0];
    let p = [0.05];

    let bad_configs = [
        ManhattanConfig {
            max_neg_log10_p: Some(0.0),
            ..Default::default()
        },
        ManhattanConfig {
            max_neg_log10_p: Some(-5.0),
            ..Default::default()
        },
        ManhattanConfig {
            max_neg_log10_p: Some(f64::NAN),
            ..Default::default()
        },
        ManhattanConfig {
            max_neg_log10_p: Some(f64::INFINITY),
            ..Default::default()
        },
        ManhattanConfig {
            alpha: f32::NAN,
            ..Default::default()
        },
        ManhattanConfig {
            alpha: f32::INFINITY,
            ..Default::default()
        },
        ManhattanConfig {
            alpha: -0.1,
            ..Default::default()
        },
        ManhattanConfig {
            alpha: 1.5,
            ..Default::default()
        },
        ManhattanConfig {
            clump_window_frac: f64::NAN,
            ..Default::default()
        },
        ManhattanConfig {
            clump_window_frac: f64::INFINITY,
            ..Default::default()
        },
        ManhattanConfig {
            clump_window_frac: -0.01,
            ..Default::default()
        },
    ];

    for cfg in &bad_configs {
        let mut ax = test_axes();
        assert!(
            matches!(
                apply_manhattan(&mut ax, &c, &pos, &p, None, cfg, &theme),
                Err(CoreError::InvalidSpec(_))
            ),
            "expected InvalidSpec for manhattan cfg {cfg:?}"
        );
        let miami_cfg = MiamiConfig {
            base: cfg.clone(),
            ..Default::default()
        };
        let mut ax_m = test_axes();
        assert!(
            matches!(
                apply_miami(
                    &mut ax_m, &c, &pos, &p, None, &c, &pos, &p, None, &miami_cfg, &theme
                ),
                Err(CoreError::InvalidSpec(_))
            ),
            "expected InvalidSpec for miami cfg {cfg:?}"
        );
    }
}

#[test]
fn manhattan_p_gt_1_custom_threshold_labels_and_hidden_thresholds_ylim() {
    let theme = Theme::ultraplot();

    // p > 1.0 must be rejected as None, while p == 1.0 maps to 0.0.
    assert_eq!(neg_log10_p_clamped(1.0, 1e-300, None), Some(0.0));
    assert_eq!(neg_log10_p_clamped(1.0001, 1e-300, None), None);

    // Custom thresholds reflected in HLine legend labels.
    let mut ax = test_axes();
    let cfg = ManhattanConfig {
        genome_wide_p: 1e-6,
        suggestive_p: Some(0.01),
        show_thresholds: true,
        ..Default::default()
    };
    apply_manhattan(&mut ax, &["chr1"], &[100.0], &[0.5], None, &cfg, &theme).unwrap();
    let labels: Vec<&str> = ax
        .patches
        .iter()
        .filter_map(|p| match p {
            PatchSpec::HLine { label, .. } => label.as_deref(),
            _ => None,
        })
        .collect();
    assert_eq!(
        labels,
        vec!["Genome-wide (p = 1e-6)", "Suggestive (p = 0.01)"]
    );

    // When show_thresholds == false, y-limits must not inflate to y_gw.
    let mut ax_no_t = test_axes();
    let cfg_no_t = ManhattanConfig {
        show_thresholds: false,
        ..Default::default()
    };
    apply_manhattan(
        &mut ax_no_t,
        &["chr1", "chr2"],
        &[100.0, 200.0],
        &[0.1, 0.2],
        None,
        &cfg_no_t,
        &theme,
    )
    .unwrap();
    let (_, y_hi) = ax_no_t.config.ylim.unwrap();
    assert!(
        y_hi < 2.0,
        "manhattan ylim inflated despite show_thresholds=false: {y_hi}"
    );

    let mut ax_miami = test_axes();
    let miami_no_t = MiamiConfig {
        base: cfg_no_t,
        ..Default::default()
    };
    apply_miami(
        &mut ax_miami,
        &["chr1"],
        &[100.0],
        &[0.1],
        None,
        &["chr1"],
        &[100.0],
        &[0.2],
        None,
        &miami_no_t,
        &theme,
    )
    .unwrap();
    let (m_lo, m_hi) = ax_miami.config.ylim.unwrap();
    assert!(
        m_lo > -2.0 && m_hi < 2.0,
        "miami ylim inflated despite show_thresholds=false: ({m_lo}, {m_hi})"
    );
}

#[test]
fn seqlogo_handles_overflowing_weights_and_validates_alphabet_sample_size_and_alpha() {
    let theme = Theme::ultraplot();

    // 1. Overflowing weights [1e308, 1e308, 0, 0] should normalize cleanly to 50/50 -> 1.0 bit.
    let huge_pwm = [1e308, 1e308, 0.0, 0.0];
    let cols = compute_seqlogo_heights(&huge_pwm, 1, &SeqLogoConfig::default()).unwrap();
    assert!((cols[0].entropy_bits - 1.0).abs() < 1e-12);
    assert!((cols[0].information_bits - 1.0).abs() < 1e-12);
    assert_eq!(cols[0].letters.len(), 2);
    assert!((cols[0].letters[0].height - 0.5).abs() < 1e-12);
    assert!((cols[0].letters[1].height - 0.5).abs() < 1e-12);

    // 2. Duplicate symbols in SeqAlphabet::Custom must be rejected.
    let dup_cfg = SeqLogoConfig {
        alphabet: SeqAlphabet::Custom(vec!['A', 'C', 'A']),
        ..Default::default()
    };
    assert!(matches!(
        compute_seqlogo_heights(&[1.0, 1.0, 1.0], 1, &dup_cfg),
        Err(CoreError::InvalidSpec(_))
    ));

    // 3. sample_size == Some(0) must be rejected.
    let zero_n_cfg = SeqLogoConfig {
        sample_size: Some(0),
        ..Default::default()
    };
    assert!(matches!(
        compute_seqlogo_heights(&[1.0, 0.0, 0.0, 0.0], 1, &zero_n_cfg),
        Err(CoreError::InvalidSpec(_))
    ));

    // 4. Non-finite or out-of-range alpha in apply_seqlogo must be rejected.
    for bad_alpha in [f32::NAN, f32::INFINITY, -0.1, 1.2] {
        let mut ax = test_axes();
        let bad_cfg = SeqLogoConfig {
            alpha: bad_alpha,
            ..Default::default()
        };
        assert!(matches!(
            apply_seqlogo(&mut ax, &[1.0, 0.0, 0.0, 0.0], 1, &bad_cfg, &theme),
            Err(CoreError::InvalidSpec(_))
        ));
    }
}

#[test]
fn upset_validates_max_64_sets_lengths_stripe_alpha_and_configures_empty_intersections() {
    let theme = Theme::ultraplot();
    let cfg = UpSetConfig::default();

    // 1. Manually constructed UpSetData with > 64 sets must return InvalidSpec without panicking.
    let too_many = UpSetData {
        set_names: (0..65).map(|i| format!("S{i}")).collect(),
        set_sizes: vec![1; 65],
        intersections: vec![UpSetIntersection {
            mask: 1,
            count: 1,
            degree: 1,
            member_sets: vec![0],
        }],
    };
    assert!(matches!(
        apply_upset_bars(&mut test_axes(), &too_many, &cfg, &theme),
        Err(CoreError::InvalidSpec(_))
    ));
    assert!(matches!(
        apply_upset_matrix(&mut test_axes(), &too_many, &cfg, &theme),
        Err(CoreError::InvalidSpec(_))
    ));
    assert!(matches!(
        apply_upset_set_sizes(&mut test_axes(), &too_many, &cfg, &theme),
        Err(CoreError::InvalidSpec(_))
    ));

    // 2. Mismatched set_sizes vs set_names must return DataLengthMismatch.
    let mismatch = UpSetData {
        set_names: vec!["A".to_string(), "B".to_string()],
        set_sizes: vec![5],
        intersections: Vec::new(),
    };
    assert!(matches!(
        apply_upset_set_sizes(&mut test_axes(), &mismatch, &cfg, &theme),
        Err(CoreError::DataLengthMismatch(_))
    ));

    // 3. Non-finite or out-of-range stripe_alpha must return InvalidSpec.
    let valid_data = compute_upset_intersections(&["A", "B"], &[0b11], &cfg).unwrap();
    for bad_alpha in [f32::NAN, f32::INFINITY, -0.1, 1.5] {
        let bad_cfg = UpSetConfig {
            stripe_alpha: bad_alpha,
            ..Default::default()
        };
        assert!(matches!(
            apply_upset_matrix(&mut test_axes(), &valid_data, &bad_cfg, &theme),
            Err(CoreError::InvalidSpec(_))
        ));
    }

    // 4. Empty intersections (e.g. filtered out by min_count) with non-empty set_names
    //    must still configure all three panels cleanly and keep limits synchronized.
    let high_min = UpSetConfig {
        min_count: 100,
        ..Default::default()
    };
    let filtered =
        compute_upset_intersections(&["A", "B", "C"], &[0b001, 0b011], &high_min).unwrap();
    assert!(filtered.intersections.is_empty());

    let mut ax_bars = test_axes();
    let mut ax_mat = test_axes();
    let mut ax_sizes = test_axes();
    apply_upset_bars(&mut ax_bars, &filtered, &high_min, &theme).unwrap();
    apply_upset_matrix(&mut ax_mat, &filtered, &high_min, &theme).unwrap();
    apply_upset_set_sizes(&mut ax_sizes, &filtered, &high_min, &theme).unwrap();

    assert!(ax_bars.validate().is_ok());
    assert!(ax_mat.validate().is_ok());
    assert!(ax_sizes.validate().is_ok());
    assert!(ax_bars.series.is_empty());
    assert_eq!(ax_bars.config.xlim, ax_mat.config.xlim);
    assert_eq!(ax_mat.config.ylim, ax_sizes.config.ylim);
    assert_eq!(
        ax_mat.config.yticklabels.as_deref(),
        Some(&["C".to_string(), "B".to_string(), "A".to_string()][..])
    );
    assert!(
        ax_mat
            .patches
            .iter()
            .any(|p| matches!(p, PatchSpec::HSpan { .. }))
    );
    assert_eq!(ax_bars.config.ylabel.as_deref(), Some("Intersection size"));
}
