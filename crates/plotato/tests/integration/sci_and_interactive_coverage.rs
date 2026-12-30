use std::collections::BTreeMap;

use plotato::{
    AlterationKind, ChoroplethConfig, ChromosomeSpec, CircosConfig, CircosTrackKind,
    CircosTrackPoint, CircosTrackSpec, Color, ControlBinding, ControlDock, CoverageTrack,
    CytometryGateConfig, DendrogramOrientation, DistanceMetric, DoseCurveInput, DoseResponseConfig,
    DropdownOption, EnergyDiagramConfig, EnergyPathway, EnergyState, Figure, GeneModel,
    GeneTrackConfig, GeoMeshConfig, GeoProjection, GeoRasterConfig, GeoRasterExtent,
    GeoScalebarConfig, GreatCircleConfig, HealpixConfig, HillshadeConfig, KeyframeStop,
    KeyframeTrackSpec, KmConfig, KmGroupInput, LabelPlacementConfig, LabelPlacementInput,
    LinkageMethod, ManhattanConfig, MiamiConfig, Molecule2D, Molecule2DConfig, NorthArrowConfig,
    OncoPrintConfig, PhyloConfig, PhyloTree, PoincareConfig, PoincareGeodesicConfig,
    PoincareNodesConfig, QuaternaryConfig, QuaternaryLineConfig, QuaternaryScatterConfig,
    RamachandranConfig, RamachandranResidue, ScRnaDotPlotConfig, SelectionBrushSpec, SeqLogoConfig,
    SkewTConfig, SkewTSoundingConfig, SliderBuilder, SmithConfig, SmithImpedanceConfig,
    SpliceJunction, StatBracket, StatBracketConfig, SwimmerConfig, SwimmerPatient, SyntenyRibbon,
    TieLineConfig, TissotConfig, UpSetConfig, UpSetData, WaterfallConfig, WaterfallEntry,
};
use plotato_core::bio::{Exon, Strand, UpSetIntersection, hierarchical_cluster};
use plotato_core::{
    AxesProjection, BrushMode, Camera3D, KeyframeEasing, KeyframeSeriesDelta, PatchTemplateOp,
    PatchTemplateValue,
};

#[test]
fn facade_bio_genomics_and_bio_stats_builders_produce_valid_svg() {
    let mut fig = Figure::new(4, 4);
    fig.size_in(16.0, 12.0);

    // 0: UpSet bars, 1: UpSet matrix, 2: UpSet set sizes
    let upset_data = UpSetData {
        set_names: vec!["A".into(), "B".into(), "C".into()],
        set_sizes: vec![4, 5, 3],
        intersections: vec![
            UpSetIntersection {
                mask: 0b001,
                count: 1,
                degree: 1,
                member_sets: vec![0],
            },
            UpSetIntersection {
                mask: 0b011,
                count: 2,
                degree: 2,
                member_sets: vec![0, 1],
            },
            UpSetIntersection {
                mask: 0b111,
                count: 1,
                degree: 3,
                member_sets: vec![0, 1, 2],
            },
            UpSetIntersection {
                mask: 0b101,
                count: 1,
                degree: 2,
                member_sets: vec![0, 2],
            },
        ],
    };
    let ucfg = UpSetConfig::default();
    fig.axes(0).upset_bars(&upset_data, &ucfg).unwrap();
    fig.axes(1).upset_matrix(&upset_data, &ucfg).unwrap();
    fig.axes(2).upset_set_sizes(&upset_data, &ucfg).unwrap();

    // 3: Gene track + coverage + splice junctions
    let gene = GeneModel {
        name: "BRCA1".into(),
        strand: Strand::Plus,
        exons: vec![
            Exon::cds(100.0, 300.0),
            Exon::cds(600.0, 850.0),
            Exon::utr(1100.0, 1400.0),
        ],
    };
    let cov = CoverageTrack {
        positions: vec![100.0, 300.0, 600.0, 850.0, 1100.0, 1400.0],
        depth: vec![12.0, 40.0, 35.0, 50.0, 20.0, 45.0],
    };
    let juncs = vec![SpliceJunction {
        start: 300.0,
        end: 600.0,
        count: 42,
        label: Some("42".into()),
    }];
    fig.axes(3)
        .gene_track(&gene, Some(&cov), &juncs, &GeneTrackConfig::default())
        .unwrap();

    // 4: SeqLogo
    let pwm = [0.7, 0.1, 0.1, 0.1, 0.1, 0.7, 0.1, 0.1, 0.1, 0.1, 0.7, 0.1];
    fig.axes(4)
        .seqlogo(pwm, 3, &SeqLogoConfig::default())
        .unwrap();

    // 5: Phylo tree
    let tree = PhyloTree::from_newick("((A:0.2,B:0.3)95:0.4,(C:0.5,D:0.1)88:0.3);").unwrap();
    let leaves = fig
        .axes(5)
        .phylo_tree(&tree, &PhyloConfig::default())
        .unwrap();
    assert_eq!(leaves.len(), 4);

    // 6: Waterfall
    let wf = vec![
        WaterfallEntry {
            patient_id: "P1".into(),
            change_pct: -45.0,
            response: None,
        },
        WaterfallEntry {
            patient_id: "P2".into(),
            change_pct: -15.0,
            response: None,
        },
        WaterfallEntry {
            patient_id: "P3".into(),
            change_pct: 25.0,
            response: None,
        },
    ];
    let wf_lay = fig
        .axes(6)
        .waterfall(&wf, &WaterfallConfig::default())
        .unwrap();
    assert_eq!(wf_lay.sorted_indices.len(), 3);

    // 7: Swimmer
    let patients = vec![
        SwimmerPatient {
            patient_id: "S1".into(),
            start_time: 0.0,
            duration: 12.0,
            cohort: "Arm A".into(),
            ongoing: true,
            events: vec![],
        },
        SwimmerPatient {
            patient_id: "S2".into(),
            start_time: 0.0,
            duration: 7.5,
            cohort: "Arm B".into(),
            ongoing: false,
            events: vec![],
        },
    ];
    let sw_lay = fig
        .axes(7)
        .swimmer(&patients, &SwimmerConfig::default())
        .unwrap();
    assert_eq!(sw_lay.sorted_indices.len(), 2);

    // 8: OncoPrint
    let alts = vec![
        vec![
            vec![AlterationKind::Missense],
            vec![AlterationKind::Truncating],
        ],
        vec![vec![AlterationKind::Amplification], vec![]],
    ];
    let op_lay = fig
        .axes(8)
        .oncoprint(
            &["TP53", "KRAS"],
            &["M1", "M2"],
            &alts,
            &OncoPrintConfig::default(),
        )
        .unwrap();
    assert_eq!(op_lay.gene_order.len(), 2);

    // 9: Ramachandran
    let residues = vec![
        RamachandranResidue {
            phi: -60.0,
            psi: -45.0,
            label: Some("Ala1".into()),
        },
        RamachandranResidue {
            phi: -120.0,
            psi: 130.0,
            label: Some("Gly2".into()),
        },
    ];
    let ram = fig
        .axes(9)
        .ramachandran(&residues, &RamachandranConfig::default())
        .unwrap();
    assert_eq!(ram.total_valid, 2);

    // 10: Circos + 11: Cytometry gate
    let chroms = vec![
        ChromosomeSpec {
            name: "chr1".into(),
            length: 100.0,
            color: Some(Color::from_hex("#2563eb").unwrap()),
            bands: vec![],
        },
        ChromosomeSpec {
            name: "chr2".into(),
            length: 80.0,
            color: Some(Color::from_hex("#dc2626").unwrap()),
            bands: vec![],
        },
    ];
    let tracks = vec![CircosTrackSpec {
        kind: CircosTrackKind::Line,
        points: vec![
            CircosTrackPoint {
                chrom_idx: 0,
                pos: 20.0,
                value: 0.3,
                color: None,
            },
            CircosTrackPoint {
                chrom_idx: 0,
                pos: 80.0,
                value: 0.8,
                color: None,
            },
        ],
        r_inner: 0.65,
        r_outer: 0.85,
        vmin: None,
        vmax: None,
        baseline: None,
        color: None,
        marker_size: 4.0,
        bar_width_frac: 0.72,
        alpha: 0.9,
        show_ring_guides: true,
        label: Some("Sig".into()),
    }];
    let ribbons = vec![SyntenyRibbon {
        src_chrom: 0,
        src_start: 10.0,
        src_end: 35.0,
        dst_chrom: 1,
        dst_start: 20.0,
        dst_end: 50.0,
        color: None,
        alpha: Some(0.4),
        inverted: false,
    }];
    let c_lay = fig
        .axes(10)
        .circos_ideogram(&chroms, &tracks, &ribbons, &CircosConfig::default())
        .unwrap();
    assert_eq!(c_lay.arcs.len(), 2);

    let gate = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]];
    let cg = fig
        .axes(11)
        .cytometry_gate(
            [0.1, 0.5, 0.6, 0.9],
            [0.1, 0.5, 0.4, 0.9],
            &gate,
            &CytometryGateConfig::default(),
        )
        .unwrap();
    assert_eq!(cg.gated_events, 2);

    // 12: KM + stat_brackets + adjust_text
    let km = fig
        .axes(12)
        .kaplan_meier(
            &[
                KmGroupInput {
                    label: "Ctrl".into(),
                    times: vec![1.0, 3.0, 5.0, 7.0],
                    events: vec![true, false, true, true],
                    color: None,
                },
                KmGroupInput {
                    label: "Drug".into(),
                    times: vec![2.0, 5.0, 8.0, 10.0],
                    events: vec![true, false, false, true],
                    color: None,
                },
            ],
            &KmConfig::default(),
        )
        .unwrap();
    assert_eq!(km.curves.len(), 2);
    fig.axes(12).stat_brackets(
        &[StatBracket {
            x1: 1.0,
            x2: 5.0,
            y: Some(1.05),
            label: Some("p < 0.05".into()),
            pvalue: Some(0.02),
        }],
        &StatBracketConfig::default(),
    );
    let placed = fig
        .axes(12)
        .adjust_text(
            &[
                LabelPlacementInput {
                    x: 2.0,
                    y: 0.7,
                    text: "A".into(),
                    font_size: Some(8.0),
                },
                LabelPlacementInput {
                    x: 2.1,
                    y: 0.72,
                    text: "B".into(),
                    font_size: Some(8.0),
                },
            ],
            Some(&[(2.0, 0.7)]),
            &LabelPlacementConfig::default(),
        )
        .unwrap();
    assert_eq!(placed.len(), 2);

    // 13: Dose-response + dendrogram + risk_table
    let fits = fig
        .axes(13)
        .dose_response(
            &[DoseCurveInput {
                label: "Inhibitor".into(),
                doses: vec![0.01, 0.1, 1.0, 10.0, 100.0],
                responses: vec![98.0, 88.0, 50.0, 12.0, 4.0],
                color: None,
                marker: None,
            }],
            &DoseResponseConfig::default(),
        )
        .unwrap();
    assert_eq!(fits.len(), 1);
    let dlay = hierarchical_cluster(
        &[0.0, 0.1, 0.2, 0.0, 5.0, 5.1],
        3,
        2,
        DistanceMetric::Euclidean,
        LinkageMethod::Average,
    )
    .unwrap();
    fig.axes(13)
        .dendrogram(&dlay, DendrogramOrientation::Top, Some("#334155"), 1.0)
        .unwrap();
    fig.axes(13).risk_table(
        &["Ctrl".into()],
        &[0.0, 5.0],
        &[vec![10, 4]],
        &[Color::from_hex("#2563eb").unwrap()],
    );

    // 14: Manhattan + Miami
    fig.axes(14)
        .manhattan(
            &["1", "1", "2", "2"],
            [1e6, 2e6, 1e6, 3e6],
            [1e-3, 1e-9, 1e-5, 0.2],
            Some(&["rs1", "rs2", "rs3", "rs4"]),
            &ManhattanConfig::default(),
        )
        .unwrap();
    fig.axes(14)
        .miami(
            &["1", "2"],
            [1e6, 2e6],
            [1e-8, 1e-3],
            None,
            &["1", "2"],
            [1e6, 2e6],
            [1e-4, 1e-7],
            None,
            &MiamiConfig::default(),
        )
        .unwrap();

    // 15: scRNA + tie_line + ternary_tie_line + molecule2d
    fig.axes(15)
        .scrna_dotplot(
            &["T-cell", "B-cell"],
            &["CD3D", "MS4A1"],
            [0.85, 0.05, 0.1, 0.9],
            [2.4, 0.1, 0.2, 2.8],
            &ScRnaDotPlotConfig::default(),
        )
        .unwrap();
    let lever = fig
        .axes(15)
        .tie_line(0.2, 0.8, 600.0, 0.45, &TieLineConfig::default())
        .unwrap();
    assert!((lever.f_alpha + lever.f_beta - 1.0).abs() < 1e-9);
    let tlever = fig
        .axes(15)
        .ternary_tie_line(
            (0.7, 0.2, 0.1),
            (0.1, 0.2, 0.7),
            (0.4, 0.2, 0.4),
            &TieLineConfig::default(),
        )
        .unwrap();
    assert!((tlever.f_alpha + tlever.f_beta - 1.0).abs() < 1e-9);
    let mol = Molecule2D::benzene();
    fig.axes(15)
        .molecule2d(&mol, &Molecule2DConfig::default())
        .unwrap();

    let svg = fig.to_svg().unwrap();
    assert!(svg.starts_with("<svg") && svg.len() > 2000);
}

#[test]
fn facade_chem_projections_geo_mesh_and_interactive_builders() {
    let mut fig = Figure::new(2, 4);
    fig.size_in(14.0, 8.0);

    // 0: Skew-T
    fig.axes(0).skewt_grid(&SkewTConfig::default());
    let sk = fig
        .axes(0)
        .skewt_sounding(
            [1000.0, 850.0, 700.0, 500.0, 300.0],
            [24.0, 14.0, 4.0, -16.0, -40.0],
            Some(&[18.0, 10.0, -2.0, -24.0, -48.0]),
            &SkewTSoundingConfig::default(),
        )
        .unwrap();
    assert!(sk.cape_j_kg >= 0.0);

    // 1: Poincare disk
    fig.axes(1).poincare_grid(&PoincareConfig::default());
    fig.axes(1).poincare_geodesics(
        &[([0.1, 0.2], [0.5, -0.3])],
        &PoincareGeodesicConfig::default(),
    );
    fig.axes(1).poincare_nodes(
        &[[0.1, 0.2], [0.5, -0.3]],
        &["u".into(), "v".into()],
        &PoincareNodesConfig::default(),
    );

    // 2: Quaternary
    fig.axes(2).quaternary_frame(&QuaternaryConfig::default());
    let ns = fig
        .axes(2)
        .quaternary_scatter(
            [0.5, 0.2],
            [0.2, 0.3],
            [0.2, 0.3],
            [0.1, 0.2],
            &QuaternaryScatterConfig::default(),
        )
        .unwrap();
    assert_eq!(ns, 2);
    let nl = fig
        .axes(2)
        .quaternary_line(
            [0.5, 0.2],
            [0.2, 0.3],
            [0.2, 0.3],
            [0.1, 0.2],
            &QuaternaryLineConfig::default(),
        )
        .unwrap();
    assert_eq!(nl, 2);

    // 3: Smith + 4: Energy diagram
    fig.axes(3).smith_grid(&SmithConfig::default());
    let gammas = fig
        .axes(3)
        .smith_impedance(
            [25.0, 50.0, 100.0],
            [-25.0, 0.0, 50.0],
            50.0,
            &SmithImpedanceConfig::default(),
        )
        .unwrap();
    assert_eq!(gammas.len(), 3);
    let ep = vec![EnergyPathway {
        name: Some("Path A".into()),
        color: None,
        linestyle: plotato::LineStyle::Solid,
        states: vec![
            EnergyState::new("R", 0.0),
            EnergyState::transition_state("TS", 15.0),
            EnergyState::new("P", -5.0),
        ],
    }];
    fig.axes(4)
        .energy_diagram(&ep, &EnergyDiagramConfig::default())
        .unwrap();

    // 5: Geo choropleth + great circle + tissot + north arrow + scalebar
    fig.axes(5).geo(GeoProjection::Robinson);
    let ch_r = fig
        .axes(5)
        .try_choropleth_countries(
            &[("USA", 40.0), ("DEU", 80.0)],
            &ChoroplethConfig::default(),
        )
        .unwrap();
    assert!(ch_r.1 >= ch_r.0);
    let gj = r#"{"type":"FeatureCollection","features":[{"type":"Feature","properties":{"v":5.0},"geometry":{"type":"Polygon","coordinates":[[[-10,-10],[10,-10],[10,10],[-10,10],[-10,-10]]]}}]}"#;
    fig.axes(5)
        .try_choropleth_geojson(gj, "v", &ChoroplethConfig::default())
        .unwrap();
    let dist = fig
        .axes(5)
        .try_great_circle(-74.0, 40.7, 2.35, 48.85, &GreatCircleConfig::default())
        .unwrap();
    assert!(dist > 5000.0);
    let nt = fig
        .axes(5)
        .try_tissot(&[0.0, 30.0], &[0.0, 45.0], 400.0, &TissotConfig::default())
        .unwrap();
    assert_eq!(nt, 2);
    fig.axes(5)
        .try_north_arrow(&NorthArrowConfig::default())
        .unwrap();
    let sb = fig
        .axes(5)
        .try_geo_scalebar(&GeoScalebarConfig::default())
        .unwrap();
    assert!(sb > 0.0);

    // 6: Geo mesh (curvilinear, rings, trimesh, healpix)
    fig.axes(6).geo(GeoProjection::PlateCarree);
    let lon2d = [-20.0, 0.0, 20.0, -20.0, 0.0, 20.0];
    let lat2d = [-10.0, -10.0, -10.0, 10.0, 10.0, 10.0];
    fig.axes(6)
        .curvilinear_quadmesh(
            lon2d,
            lat2d,
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            2,
            3,
            &GeoMeshConfig::default(),
        )
        .unwrap();
    fig.axes(6)
        .geo_mesh_rings(
            &[vec![(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]],
            [3.0],
            &GeoMeshConfig::default(),
        )
        .unwrap();
    fig.axes(6)
        .geo_trimesh(
            [0.0, 15.0, 5.0],
            [0.0, 0.0, 12.0],
            &[[0, 1, 2]],
            [2.0],
            &GeoMeshConfig::default(),
        )
        .unwrap();
    let nside1_pix = vec![1.0; 12];
    fig.axes(6)
        .healpix(&nside1_pix, &HealpixConfig::default())
        .unwrap();

    // 7: Geo imshow + hillshade
    fig.axes(7).geo(GeoProjection::PlateCarree);
    let ext = GeoRasterExtent::new(-30.0, 30.0, -15.0, 15.0);
    fig.axes(7)
        .geo_imshow([1.0, 2.0, 3.0, 4.0], 2, 2, ext, &GeoRasterConfig::default())
        .unwrap();
    fig.axes(7)
        .try_hillshade(
            [10.0, 20.0, 30.0, 15.0, 40.0, 25.0, 5.0, 15.0, 10.0],
            3,
            3,
            &HillshadeConfig::default(),
        )
        .unwrap();

    // Interactive builders
    fig.set_control_dock(ControlDock::Bottom);
    let slider = SliderBuilder::new("t", 0.0..=1.0)
        .label("Time")
        .step(0.1)
        .value(0.5)
        .unit("s")
        .format("{:.1}")
        .play(15.0)
        .throttle_ms(16)
        .host_callback(false)
        .binding(ControlBinding::JsonPatchTemplate {
            ops: vec![PatchTemplateOp {
                op: "replace".into(),
                path: "/suptitle".into(),
                value: Some(PatchTemplateValue::FormatString {
                    template: "t={value:.1}".into(),
                    precision: Some(1),
                }),
            }],
            layout_invariant: true,
        });
    fig.add_slider(slider).unwrap();
    fig.add_toggle(
        "grid",
        "Grid",
        true,
        vec![ControlBinding::GridVisibility { axes_ids: vec![4] }],
    )
    .unwrap();
    let mut presets = BTreeMap::new();
    presets.insert(
        "top".into(),
        Camera3D {
            elev_deg: 80.0,
            azim_deg: 45.0,
            distance: 3.0,
            ..Camera3D::default()
        },
    );
    // Camera preset on non-3D axes is rejected
    assert!(
        fig.add_dropdown(
            "cam",
            "Camera",
            vec![DropdownOption {
                value: "top".into(),
                label: "Top".into(),
            }],
            "top",
            vec![ControlBinding::CameraPreset {
                axes_id: 4,
                presets: presets.clone(),
            }],
        )
        .is_err()
    );
    fig.add_keyframes(KeyframeTrackSpec {
        id: "t".into(),
        easing: KeyframeEasing::Linear,
        lock_bounds: false,
        frames: vec![
            KeyframeStop {
                at: 0.0,
                key: None,
                label: Some("Start".into()),
                series_deltas: vec![KeyframeSeriesDelta {
                    axes_id: 4,
                    series_index: 0,
                    x: None,
                    y: Some(vec![0.0, 1.0]),
                    z: None,
                    heights: None,
                    sizes: None,
                    c_values: None,
                    alpha: Some(0.5),
                }],
                axes_deltas: vec![],
                patch: vec![],
            },
            KeyframeStop {
                at: 1.0,
                key: None,
                label: Some("End".into()),
                series_deltas: vec![],
                axes_deltas: vec![],
                patch: vec![],
            },
        ],
    })
    .unwrap();
    fig.link_axes(&[4, 5], true, true).unwrap();
    fig.enable_brush(SelectionBrushSpec {
        id: "b1".into(),
        axes_ids: vec![4, 5],
        modes: vec![BrushMode::Box, BrushMode::Lasso],
        default_mode: BrushMode::Box,
        linked: true,
        unselected_alpha: 0.25,
        highlight_color: None,
        host_callback: false,
    })
    .unwrap();
    assert!(fig.interactive().is_some());
    let plain = fig.without_interactive();
    assert!(plain.interactive().is_none());

    let svg = fig.to_svg().unwrap();
    assert!(svg.starts_with("<svg") && svg.len() > 1500);

    // 3D figure for valid CameraPreset dropdown + link_cameras
    let mut fig3d = Figure::new(1, 2);
    fig3d.spec_mut().axes_mut(0).unwrap().projection = AxesProjection::ThreeD(Camera3D::default());
    fig3d.spec_mut().axes_mut(1).unwrap().projection = AxesProjection::ThreeD(Camera3D::default());
    fig3d
        .add_dropdown(
            "cam",
            "Camera",
            vec![DropdownOption {
                value: "top".into(),
                label: "Top".into(),
            }],
            "top",
            vec![ControlBinding::CameraPreset {
                axes_id: 0,
                presets,
            }],
        )
        .unwrap();
    fig3d.link_cameras(&[0, 1], true, false).unwrap();
    assert!(fig3d.interactive().is_some());
}
