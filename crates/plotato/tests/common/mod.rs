//! Shared figure-suite builders for visual consistency tests and visual snapshot generation.

use plotato::{
    AlterationKind, AxesProjection, AxisSegment, BasemapPreset, Camera3D, ChromosomeSpec,
    CircosConfig, CircosTrackKind, CircosTrackPoint, CircosTrackSpec, CladeHighlight, Color,
    ConnectorStyle, CyclicVoltammetryConfig, CytometryGateConfig, DendrogramOrientation,
    DistanceMetric, DoseCurveInput, DoseResponseConfig, EnergyBracket, EnergyDiagramConfig,
    EnergyPathway, EnergyState, Figure, GreatCircleConfig, KmConfig, KmGroupInput, LegendLocation,
    LinkageMethod, LogicleParams, ManhattanConfig, Molecule2D, Molecule2DConfig, MsMirrorConfig,
    NmrSpectrumConfig, NyquistConfig, OncoPrintConfig, PhyloConfig, PhyloLayoutKind,
    PoincareConfig, PoincareGeodesicConfig, PoincareNodesConfig, PolarConfig, QuaternaryConfig,
    QuaternaryLineConfig, QuaternaryScatterConfig, RadarConfig, RamachandranConfig,
    RamachandranResidue, ScaleKind, SeqAlphabet, SeqLogoConfig, ShareMode, Side, SkewTConfig,
    SkewTSoundingConfig, SmithConfig, SmithImpedanceConfig, StatBracket, StatBracketConfig,
    StereonetConfig, StereonetPlanesConfig, StereonetPolesConfig, SyntenyRibbon, Theme,
    hierarchical_cluster, parse_newick, split_xy_into_segments, subplots,
};

/// Stable, dependency-free 128-bit FNV-1a digest (two independent 64-bit lanes).
pub fn fnv1a_hex(bytes: &[u8]) -> String {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x84222325cbf29ce4;
    for (i, &b) in bytes.iter().enumerate() {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x00000100000001b3);
        h2 ^= u64::from(b).wrapping_add((i as u64).wrapping_mul(31));
        h2 = h2.wrapping_mul(0x00000100000001b3);
    }
    format!("{h1:016x}{h2:016x}")
}

pub fn make_clean_host(fig: &mut Figure, idx: usize, title: &str) {
    fig.axes(idx)
        .spines(false, false, false, false)
        .xticks(Vec::<f64>::new())
        .yticks(Vec::<f64>::new())
        .xlim(0.0, 1.0)
        .ylim(0.0, 1.0)
        .title(title);
}

fn build_geo_extended_projections() -> Figure {
    let mut fig = subplots(2, 2);
    fig.size_in(10.0, 7.8)
        .dpi(100.0)
        .suptitle("Extended Geographic Projections")
        .abc("(a)")
        .share(ShareMode::None);

    // 0: Spilhaus with coastlines + land fill + trans-oceanic great-circle routes
    fig.axes(0)
        .geo_named("spilhaus", None, None)
        .expect("spilhaus projection")
        .basemap(BasemapPreset::Ocean)
        .title("Spilhaus World Ocean");
    fig.axes(0)
        .great_circle(-122.4, 37.8, 139.7, 35.7, &GreatCircleConfig::default())
        .expect("Pacific route");
    fig.axes(0)
        .great_circle(18.4, -33.9, 151.2, -33.9, &GreatCircleConfig::default())
        .expect("Indian Ocean route");
    fig.axes(0)
        .great_circle(-70.0, -55.0, 174.8, -41.3, &GreatCircleConfig::default())
        .expect("Southern Ocean route");

    // 1: HEALPix
    fig.axes(1)
        .geo_named("healpix", Some(0.0), None)
        .expect("healpix projection")
        .basemap(BasemapPreset::Physical)
        .title("HEALPix");

    // 2: Natural Earth
    fig.axes(2)
        .geo_named("natural_earth", Some(10.0), None)
        .expect("natural_earth projection")
        .basemap(BasemapPreset::Voyager)
        .title("Natural Earth");
    fig.axes(2)
        .great_circle(-74.0, 40.7, 139.7, 35.7, &GreatCircleConfig::default())
        .expect("NYC-Tokyo route");

    // 3: Bonne
    fig.axes(3)
        .geo_named("bonne", Some(15.0), Some(45.0))
        .expect("bonne projection")
        .basemap(BasemapPreset::Minimal)
        .title("Bonne (45°N)");

    fig
}

fn build_sci_projections_suite() -> Figure {
    let mut fig = subplots(2, 3);
    fig.size_in(12.6, 7.8)
        .dpi(100.0)
        .suptitle("Scientific Projections Suite")
        .abc("(a)")
        .share(ShareMode::None);

    // 0: Stereonet (planes, poles, small circle)
    fig.axes(0)
        .stereonet_grid(&StereonetConfig::default())
        .stereonet_planes(
            &[35.0, 145.0, 255.0],
            &[40.0, 62.0, 48.0],
            &StereonetPlanesConfig::default(),
        )
        .stereonet_plane_poles(
            &[35.0, 145.0, 255.0],
            &[40.0, 62.0, 48.0],
            &StereonetPolesConfig::default(),
        )
        .stereonet_small_circle(120.0, 35.0, 20.0, &StereonetPlanesConfig::default())
        .title("Schmidt Stereonet");

    // 1: Smith Chart
    fig.axes(1)
        .smith_grid(&SmithConfig::default())
        .title("Smith Chart");
    fig.axes(1)
        .smith_impedance(
            &[15.0, 32.0, 50.0, 78.0, 130.0],
            &[-45.0, -18.0, 0.0, 28.0, 52.0],
            50.0,
            &SmithImpedanceConfig {
                label: Some("S11".to_string()),
                ..SmithImpedanceConfig::default()
            },
        )
        .expect("smith impedance");

    // 2: Skew-T Log-P
    fig.axes(2)
        .skewt_grid(&SkewTConfig::default())
        .title("Skew-T Log-P");
    fig.axes(2)
        .skewt_sounding(
            &[1000.0, 925.0, 850.0, 700.0, 500.0, 300.0, 200.0],
            &[28.0, 22.0, 16.0, 5.0, -14.0, -39.0, -54.0],
            Some(&[21.0, 17.0, 12.0, -2.0, -24.0, -48.0, -62.0]),
            &SkewTSoundingConfig::default(),
        )
        .expect("skewt sounding");

    // 3: Poincare hyperbolic disk
    let p_nodes = [[-0.55, 0.12], [0.46, 0.34], [0.08, -0.58], [-0.15, 0.56]];
    let p_edges = [
        (p_nodes[0], p_nodes[1]),
        (p_nodes[1], p_nodes[2]),
        (p_nodes[2], p_nodes[0]),
        (p_nodes[0], p_nodes[3]),
        (p_nodes[3], p_nodes[1]),
    ];
    let p_labels: Vec<String> = ["u", "v", "w", "z"].into_iter().map(String::from).collect();
    fig.axes(3)
        .poincare_grid(&PoincareConfig::default())
        .poincare_geodesics(&p_edges, &PoincareGeodesicConfig::default())
        .poincare_nodes(&p_nodes, &p_labels, &PoincareNodesConfig::default())
        .title("Poincare Disk");

    // 4: Quaternary composition tetrahedron
    fig.axes(4)
        .quaternary_frame(&QuaternaryConfig::default())
        .title("Quaternary Phase");
    fig.axes(4)
        .quaternary_scatter(
            &[0.60, 0.25, 0.15, 0.35, 0.10, 0.45],
            &[0.20, 0.45, 0.25, 0.25, 0.15, 0.20],
            &[0.10, 0.20, 0.45, 0.20, 0.35, 0.20],
            &[0.10, 0.10, 0.15, 0.20, 0.40, 0.15],
            &QuaternaryScatterConfig::default(),
        )
        .expect("quaternary scatter");
    fig.axes(4)
        .quaternary_line(
            &[0.70, 0.40, 0.15],
            &[0.10, 0.30, 0.45],
            &[0.10, 0.20, 0.25],
            &[0.10, 0.10, 0.15],
            &QuaternaryLineConfig::default(),
        )
        .expect("quaternary line");

    // 5: Broken X-axis via paired side-by-side insets
    make_clean_host(&mut fig, 5, "Broken X-Axis");
    let left_id = fig.axes(5).inset([0.08, 0.16, 0.40, 0.76], false).id();
    let right_id = fig.axes(5).inset([0.55, 0.16, 0.40, 0.76], false).id();
    let segs = [AxisSegment::new(0.0, 10.0), AxisSegment::new(90.0, 100.0)];
    let bx = [0.5, 2.5, 5.0, 7.5, 9.5, 91.0, 94.0, 97.0, 99.5];
    let by = [1.0, 2.4, 3.8, 2.9, 4.2, 6.1, 7.8, 7.0, 8.9];
    let split = split_xy_into_segments(&bx, &by, &segs);
    fig.axes_by_id(left_id)
        .plot(&split[0].0, &split[0].1, Some("Early"))
        .ylim(0.0, 10.0)
        .ylabel("Response");
    fig.axes_by_id(right_id)
        .plot(&split[1].0, &split[1].1, Some("Late"))
        .ylim(0.0, 10.0);
    fig.broken_x(&[left_id, right_id], &segs, 6.0, false)
        .expect("broken_x configuration");

    fig
}

fn build_chemistry_suite() -> Figure {
    let mut fig = subplots(2, 2);
    fig.size_in(11.0, 8.2)
        .dpi(100.0)
        .suptitle("Chemistry & Spectroscopy Suite")
        .abc("(a)")
        .share(ShareMode::None);

    // 0: Reaction energy diagram with \ce{...} formulas
    let pathways = vec![
        EnergyPathway::new(vec![
            EnergyState::new(r"\ce{CO2 + H2O}", 0.0),
            EnergyState::transition_state(r"\ce{TS1^\ddagger}", 26.4),
            EnergyState::new(r"\ce{H2CO3}", -4.8),
        ])
        .with_name("Uncatalyzed"),
        EnergyPathway::new(vec![
            EnergyState::new(r"\ce{CO2 + H2O}", 0.0),
            EnergyState::transition_state(r"\ce{TS2^\ddagger}", 14.2),
            EnergyState::new(r"\ce{H2CO3}", -4.8),
        ])
        .with_name("Catalyzed"),
    ];
    let ed_cfg = EnergyDiagramConfig {
        connector_style: ConnectorStyle::Smooth,
        brackets: vec![EnergyBracket::new(0, 1).with_pathway(0)],
        ..EnergyDiagramConfig::default()
    };
    fig.axes(0)
        .energy_diagram(&pathways, &ed_cfg)
        .expect("energy diagram")
        .title(r"Hydration Profile (\ce{CO2 + H2O -> H2CO3})");

    // 1: 1H NMR spectrum (top inset) + MS mirror plot (bottom inset)
    make_clean_host(&mut fig, 1, "1H NMR & MS Mirror");
    let nmr_id = fig.axes(1).inset([0.12, 0.56, 0.85, 0.39], false).id();
    let ppm: Vec<f64> = (0..180).map(|i| i as f64 * 0.06).collect();
    let inten: Vec<f64> = ppm
        .iter()
        .map(|&p| {
            1.0 * (-(p - 7.26).powi(2) / 0.015).exp()
                + 0.72 * (-(p - 3.68).powi(2) / 0.020).exp()
                + 0.58 * (-(p - 2.14).powi(2) / 0.018).exp()
                + 0.35 * (-(p - 1.25).powi(2) / 0.025).exp()
        })
        .collect();
    fig.axes_by_id(nmr_id)
        .nmr_spectrum(&ppm, &inten, &NmrSpectrumConfig::default())
        .expect("nmr spectrum");

    let ms_id = fig.axes(1).inset([0.12, 0.08, 0.85, 0.37], false).id();
    let q_mz = [55.05, 77.04, 91.05, 105.03, 122.04, 138.07, 152.08];
    let q_int = [28.0, 62.0, 100.0, 74.0, 45.0, 19.0, 82.0];
    let r_mz = [55.05, 77.04, 91.05, 105.03, 120.02, 138.07, 152.08];
    let r_int = [25.0, 58.0, 96.0, 78.0, 30.0, 21.0, 85.0];
    fig.axes_by_id(ms_id)
        .ms_mirror(&q_mz, &q_int, &r_mz, &r_int, &MsMirrorConfig::default())
        .expect("ms mirror");

    // 2: Cyclic voltammetry (top inset) + EIS Nyquist (bottom inset)
    make_clean_host(&mut fig, 2, "Electrochemistry (CV & Nyquist)");
    let cv_id = fig.axes(2).inset([0.14, 0.56, 0.83, 0.39], false).id();
    let cv_n = 80usize;
    let mut pot = Vec::with_capacity(cv_n);
    let mut cur = Vec::with_capacity(cv_n);
    for i in 0..40 {
        let e = -0.3 + 1.0 * (i as f64 / 39.0);
        let j = 0.25 + 4.8 * (-(e - 0.24).powi(2) / 0.018).exp() - 0.35 * (e - 0.5).max(0.0);
        pot.push(e);
        cur.push(j);
    }
    for i in 0..40 {
        let e = 0.7 - 1.0 * (i as f64 / 39.0);
        let j = -0.25 - 4.4 * (-(e - 0.16).powi(2) / 0.018).exp() + 0.3 * (0.0 - e).max(0.0);
        pot.push(e);
        cur.push(j);
    }
    fig.axes_by_id(cv_id)
        .cyclic_voltammetry(&pot, &cur, &CyclicVoltammetryConfig::default())
        .expect("cyclic voltammetry");

    let nyq_id = fig.axes(2).inset([0.14, 0.08, 0.83, 0.37], false).id();
    let rs = 12.0_f64;
    let rct = 68.0_f64;
    let cdl = 2.0e-5_f64;
    let freqs: Vec<f64> = (0..28)
        .map(|i| 10.0_f64.powf(4.0 - 4.5 * (i as f64 / 27.0)))
        .collect();
    let mut z_re = Vec::with_capacity(freqs.len());
    let mut z_im = Vec::with_capacity(freqs.len());
    for &f in &freqs {
        let w = 2.0 * std::f64::consts::PI * f;
        let denom = 1.0 + (w * rct * cdl).powi(2);
        let warburg = 6.0 / w.sqrt();
        z_re.push(rs + rct / denom + warburg);
        z_im.push(-(w * rct * rct * cdl / denom + warburg));
    }
    fig.axes_by_id(nyq_id)
        .nyquist(&z_re, &z_im, Some(&freqs), &NyquistConfig::default())
        .expect("nyquist");

    // 3: 2D molecular structure (Caffeine)
    fig.axes(3)
        .molecule2d(&Molecule2D::caffeine(), &Molecule2DConfig::default())
        .expect("molecule2d")
        .title("Caffeine (2D Structure)");

    fig
}

fn build_biosciences_suite() -> Figure {
    let mut fig = subplots(2, 3);
    fig.size_in(13.6, 8.6)
        .dpi(100.0)
        .suptitle("Biosciences & Clinical Suite")
        .abc("(a)")
        .share(ShareMode::None);

    // 0: Kaplan-Meier survival (top inset) + 4PL Hill dose-response (bottom inset)
    make_clean_host(&mut fig, 0, "Survival & Dose-Response");
    let km_id = fig.axes(0).inset([0.14, 0.56, 0.83, 0.39], false).id();
    fig.axes_by_id(km_id)
        .kaplan_meier(
            &[
                KmGroupInput::new(
                    "Control",
                    vec![1.0, 2.5, 4.0, 5.5, 7.0, 8.5, 10.0, 12.0],
                    vec![true, true, false, true, true, false, true, true],
                ),
                KmGroupInput::new(
                    "Therapy",
                    vec![2.0, 4.5, 6.0, 9.0, 11.0, 14.0, 16.0, 18.0],
                    vec![true, false, true, false, true, false, true, false],
                ),
            ],
            &KmConfig::default(),
        )
        .expect("kaplan_meier");

    let dr_id = fig.axes(0).inset([0.14, 0.08, 0.83, 0.37], false).id();
    let doses = vec![0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0];
    let resp_a: Vec<f64> = doses
        .iter()
        .map(|&d| 5.0 + 95.0 / (1.0 + (d / 0.8_f64).powf(1.3)))
        .collect();
    let resp_b: Vec<f64> = doses
        .iter()
        .map(|&d| 8.0 + 90.0 / (1.0 + (d / 6.5_f64).powf(1.1)))
        .collect();
    fig.axes_by_id(dr_id)
        .dose_response(
            &[
                DoseCurveInput::new("Lead A", doses.clone(), resp_a),
                DoseCurveInput::new("Lead B", doses, resp_b),
            ],
            &DoseResponseConfig::default(),
        )
        .expect("dose_response");

    // 1: Manhattan GWAS (top inset) + Sequence logo (bottom inset)
    make_clean_host(&mut fig, 1, "GWAS Manhattan & Motif Logo");
    let man_id = fig.axes(1).inset([0.14, 0.56, 0.83, 0.39], false).id();
    let mut m_chroms = Vec::new();
    let mut m_pos = Vec::new();
    let mut m_p = Vec::new();
    let mut m_lbl = Vec::new();
    let chr_names = ["1", "2", "3", "4", "5", "6"];
    for (ci, &chr) in chr_names.iter().enumerate() {
        for j in 0..14 {
            let pos = (j as f64 + 1.0) * 1.2e6;
            let base_p = 0.01 * (1.0 + ((ci * 7 + j * 3) % 9) as f64);
            let (pval, lbl) = if ci == 1 && j == 7 {
                (2.5e-10, "BRCA1")
            } else if ci == 4 && j == 5 {
                (8.0e-9, "TP53")
            } else if ci == 2 && j == 10 {
                (4.0e-6, "")
            } else {
                (base_p, "")
            };
            m_chroms.push(chr);
            m_pos.push(pos);
            m_p.push(pval);
            m_lbl.push(lbl);
        }
    }
    fig.axes_by_id(man_id)
        .manhattan(
            &m_chroms,
            &m_pos,
            &m_p,
            Some(&m_lbl),
            &ManhattanConfig::default(),
        )
        .expect("manhattan");

    let logo_id = fig.axes(1).inset([0.14, 0.08, 0.83, 0.37], false).id();
    // 6-position TATA-box DNA motif (row-major 6 x 4 for A, C, G, T)
    let pwm = [
        0.04, 0.03, 0.03, 0.90, // T
        0.92, 0.02, 0.03, 0.03, // A
        0.05, 0.02, 0.03, 0.90, // T
        0.88, 0.03, 0.04, 0.05, // A
        0.55, 0.03, 0.02, 0.40, // A/T
        0.85, 0.05, 0.05, 0.05, // A
    ];
    fig.axes_by_id(logo_id)
        .seqlogo(
            &pwm,
            6,
            &SeqLogoConfig {
                alphabet: SeqAlphabet::Dna,
                ..SeqLogoConfig::default()
            },
        )
        .expect("seqlogo");

    // 2: Circular phylogenetic tree with curved clade highlight labels
    let tree = parse_newick(
        "(((Human:0.12,Chimp:0.11)98:0.18,(Mouse:0.25,Rat:0.22)95:0.15)99:0.20,((Zebrafish:0.35,Medaka:0.32)92:0.25,Frog:0.42)88:0.18);",
    )
    .expect("parse newick");
    let phylo_cfg = PhyloConfig {
        layout: PhyloLayoutKind::Circular,
        clade_highlights: vec![
            CladeHighlight::new(
                vec!["Human".into(), "Mouse".into()],
                Color::from_srgb_u8(0x2b, 0x6c, 0xb0),
            )
            .with_label("Mammalia"),
            CladeHighlight::new(
                vec!["Zebrafish".into(), "Frog".into()],
                Color::from_srgb_u8(0x2f, 0x85, 0x5a),
            )
            .with_label("Anamnia"),
        ],
        ..PhyloConfig::default()
    };
    fig.axes(2)
        .phylo_tree(&tree, &phylo_cfg)
        .expect("circular phylo_tree");
    fig.axes(2).title("Circular Phylogeny");

    // 3: OncoPrint (top inset) + Ramachandran (bottom inset)
    make_clean_host(&mut fig, 3, "OncoPrint & Ramachandran");
    let onco_id = fig.axes(3).inset([0.16, 0.56, 0.81, 0.39], false).id();
    let genes = ["TP53", "KRAS", "PIK3CA", "EGFR"];
    let samples = ["P1", "P2", "P3", "P4", "P5", "P6"];
    let alts = vec![
        vec![
            vec![AlterationKind::Truncating],
            vec![AlterationKind::Missense],
            vec![AlterationKind::Truncating, AlterationKind::DeepDeletion],
            vec![],
            vec![AlterationKind::Missense],
            vec![],
        ],
        vec![
            vec![AlterationKind::Missense],
            vec![AlterationKind::Amplification],
            vec![],
            vec![AlterationKind::Missense],
            vec![],
            vec![AlterationKind::Missense],
        ],
        vec![
            vec![],
            vec![AlterationKind::Amplification],
            vec![AlterationKind::Missense],
            vec![],
            vec![AlterationKind::Splice],
            vec![],
        ],
        vec![
            vec![AlterationKind::Amplification],
            vec![],
            vec![],
            vec![AlterationKind::Fusion],
            vec![],
            vec![AlterationKind::Missense],
        ],
    ];
    fig.axes_by_id(onco_id)
        .oncoprint(&genes, &samples, &alts, &OncoPrintConfig::default())
        .expect("oncoprint");

    let rama_id = fig.axes(3).inset([0.16, 0.08, 0.81, 0.37], false).id();
    let residues = vec![
        RamachandranResidue::new(-62.0, -43.0),
        RamachandranResidue::new(-58.0, -47.0),
        RamachandranResidue::new(-68.0, -35.0),
        RamachandranResidue::new(-120.0, 132.0),
        RamachandranResidue::new(-135.0, 145.0),
        RamachandranResidue::new(-105.0, 125.0),
        RamachandranResidue::new(56.0, 38.0),
        RamachandranResidue::new(92.0, -72.0).with_label("GLY 84"),
    ];
    fig.axes_by_id(rama_id)
        .ramachandran(&residues, &RamachandranConfig::default())
        .expect("ramachandran");

    // 4: Circos chromosome ideogram with radial track + synteny ribbons
    let chroms = vec![
        ChromosomeSpec::new("chr1", 100.0).with_color(Color::from_srgb_u8(0x2b, 0x6c, 0xb0)),
        ChromosomeSpec::new("chr2", 85.0).with_color(Color::from_srgb_u8(0xd9, 0x77, 0x06)),
        ChromosomeSpec::new("chr3", 75.0).with_color(Color::from_srgb_u8(0x2f, 0x85, 0x5a)),
        ChromosomeSpec::new("chr4", 65.0).with_color(Color::from_srgb_u8(0x9b, 0x2c, 0x2c)),
    ];
    let track_pts: Vec<CircosTrackPoint> = (0..4)
        .flat_map(|ci| {
            (0..8).map(move |k| {
                let pos = (k as f64 + 0.5) * 8.0;
                let val = 0.25 + 0.7 * (((ci * 5 + k * 3) % 7) as f64 / 6.0);
                CircosTrackPoint::new(ci, pos, val)
            })
        })
        .collect();
    let tracks = vec![CircosTrackSpec::new(
        CircosTrackKind::Bar,
        0.74,
        0.88,
        track_pts,
    )];
    let ribbons = vec![
        SyntenyRibbon::new(0, 15.0, 38.0, 2, 10.0, 32.0),
        SyntenyRibbon::new(1, 20.0, 45.0, 3, 18.0, 40.0),
        SyntenyRibbon::new(0, 62.0, 82.0, 1, 55.0, 72.0),
    ];
    fig.axes(4)
        .circos_ideogram(&chroms, &tracks, &ribbons, &CircosConfig::default())
        .expect("circos_ideogram");
    fig.axes(4).title("Circos Synteny");

    // 5: Logicle cytometry gate + stat brackets + hierarchical dendrogram
    make_clean_host(&mut fig, 5, "Logicle Gate, Brackets & Dendrogram");
    let dendro_id = fig.axes(5).inset([0.14, 0.76, 0.83, 0.20], false).id();
    let cluster_data = [
        0.1, 0.2, 0.1, //
        0.2, 0.3, 0.2, //
        2.0, 1.9, 2.2, //
        2.2, 2.1, 2.0, //
        4.5, 4.4, 4.7, //
        4.8, 4.6, 4.9, //
    ];
    let dendro = hierarchical_cluster(
        &cluster_data,
        6,
        3,
        DistanceMetric::Euclidean,
        LinkageMethod::Average,
    )
    .expect("hierarchical_cluster");
    fig.axes_by_id(dendro_id)
        .dendrogram(&dendro, DendrogramOrientation::Top, None, 1.2)
        .expect("dendrogram");

    let cyto_id = fig.axes(5).inset([0.14, 0.08, 0.83, 0.62], false).id();
    let mut cx = Vec::with_capacity(48);
    let mut cy = Vec::with_capacity(48);
    for i in 0..24 {
        let a = i as f64 * 0.41;
        // Negative/low background cluster near zero (exercises Logicle linear region)
        cx.push(-60.0 + 180.0 * a.sin());
        cy.push(-40.0 + 160.0 * a.cos());
    }
    for i in 0..24 {
        let a = i as f64 * 0.37;
        // High double-positive gated T-cell population
        cx.push(18_000.0 + 12_000.0 * a.sin());
        cy.push(24_000.0 + 15_000.0 * a.cos());
    }
    let gate_poly = [
        [2_500.0, 4_000.0],
        [80_000.0, 4_000.0],
        [80_000.0, 95_000.0],
        [2_500.0, 95_000.0],
    ];
    let cyto_cfg = CytometryGateConfig {
        gate_name: Some("CD4+ T".to_string()),
        x_logicle: Some(LogicleParams::default()),
        y_logicle: Some(LogicleParams::default()),
        transform_gate_vertices: true,
        show_counts: true,
        ..CytometryGateConfig::default()
    };
    fig.axes_by_id(cyto_id)
        .cytometry_gate(&cx, &cy, &gate_poly, &cyto_cfg)
        .expect("cytometry_gate");
    fig.axes_by_id(cyto_id).stat_brackets(
        &[StatBracket::with_pvalue(0.22, 0.78, 0.0012)],
        &StatBracketConfig::default(),
    );

    fig
}

pub fn build_sci_cases() -> Vec<(&'static str, Figure)> {
    vec![
        ("geo_extended_projections", build_geo_extended_projections()),
        ("sci_projections_suite", build_sci_projections_suite()),
        ("chemistry_suite", build_chemistry_suite()),
        ("biosciences_suite", build_biosciences_suite()),
    ]
}

pub fn build_cases() -> Vec<(&'static str, Figure)> {
    // 1. Line + scatter + legend + formatting
    let x: Vec<f64> = (0..60).map(|i| i as f64 * 0.1).collect();
    let y1: Vec<f64> = x.iter().map(|&v| v.sin()).collect();
    let y2: Vec<f64> = x.iter().step_by(6).map(|&v| v.cos()).collect();
    let x2: Vec<f64> = x.iter().step_by(6).copied().collect();

    let mut f_line = subplots(1, 1);
    f_line.size_in(5.0, 3.2).dpi(150.0);
    f_line
        .axes(0)
        .plot(&x, &y1, Some("sin(x)"))
        .scatter(&x2, &y2, Some("cos(x)"))
        .title("Deterministic Line + Scatter")
        .xlabel("x (rad)")
        .ylabel("amplitude")
        .grid(true)
        .legend(LegendLocation::UpperRight);

    // 2. Multi-subplot 1x2 with heatmap + outer colorbar + a-b-c labels
    let field: Vec<f64> = (0..64)
        .map(|k| {
            let r = (k / 8) as f64 / 7.0;
            let c = (k % 8) as f64 / 7.0;
            (r * std::f64::consts::PI).sin() * (c * std::f64::consts::PI).cos()
        })
        .collect();
    let mut f_multi = subplots(1, 2);
    f_multi
        .size_in(7.2, 3.1)
        .suptitle("Multi-Panel Visual Baseline")
        .abc("A.");
    f_multi
        .axes(0)
        .bar(&[1.0, 2.0, 3.0, 4.0], &[2.5, 4.1, 3.3, 5.2], Some("Series"))
        .title("Bars")
        .xlabel("Category")
        .ylabel("Value");
    f_multi
        .axes(1)
        .heatmap(&field, 8, 8, "IceFire")
        .title("Heatmap")
        .colorbar(Side::Right, "IceFire", -1.0, 1.0, Some("Signal"));

    // 3. Log scale + fill_between + dark theme
    let lx: Vec<f64> = (1..=30).map(|i| i as f64).collect();
    let ly_hi: Vec<f64> = lx.iter().map(|&v| v * v + 4.0).collect();
    let ly_lo: Vec<f64> = lx.iter().map(|&v| (v * v * 0.5).max(1.0)).collect();
    let mut f_log = subplots(1, 1);
    f_log.theme(Theme::dark()).size_in(4.8, 3.2);
    f_log
        .axes(0)
        .fill_between(&lx, &ly_lo, &ly_hi, Some("Band"))
        .plot(&lx, &ly_hi, Some("Upper"))
        .yscale(ScaleKind::Log { base: 10.0 })
        .title("Dark Log Scale")
        .xlabel("Step")
        .ylabel("Magnitude")
        .legend(LegendLocation::UpperLeft);

    // 4. Histogram
    let samples: Vec<f64> = (0..120)
        .map(|i| ((i as f64 * 0.37).sin() + (i as f64 * 0.13).cos()) * 2.0)
        .collect();
    let mut f_hist = subplots(1, 1);
    f_hist.size_in(4.5, 3.0);
    f_hist
        .axes(0)
        .histogram(&samples, 16, Some("Samples"))
        .title("Histogram Baseline")
        .xlabel("Value")
        .ylabel("Count");

    let mut cases = vec![
        ("line_scatter_legend", f_line),
        ("multi_subplot_heatmap_colorbar", f_multi),
        ("dark_log_fill_between", f_log),
        ("histogram_baseline", f_hist),
    ];
    cases.extend(build_sci_cases());
    cases
}

#[allow(dead_code)]
fn build_polar_taylor_radar_3d() -> Figure {
    let mut fig = subplots(2, 2);
    fig.size_in(10.0, 7.6)
        .dpi(100.0)
        .suptitle("Polar, Radar, Taylor & 3D Surface")
        .abc("(a)")
        .share(ShareMode::None);

    // 0: Polar plot (multi-series rose + cardioid)
    let theta: Vec<f64> = (0..=72)
        .map(|i| i as f64 * std::f64::consts::TAU / 72.0)
        .collect();
    let r_rose: Vec<f64> = theta
        .iter()
        .map(|&t| 1.0 + 0.45 * (4.0 * t).cos())
        .collect();
    let r_card: Vec<f64> = theta
        .iter()
        .map(|&t| 0.78 + 0.32 * (t - 0.5).sin())
        .collect();
    fig.axes(0)
        .polar(PolarConfig {
            theta0_deg: 90.0,
            theta_dir: -1.0,
            ..PolarConfig::default()
        })
        .plot(&theta, &r_rose, Some("Rose"))
        .plot(&theta, &r_card, Some("Cardioid"))
        .title("Polar Harmonics")
        .legend(LegendLocation::UpperRight);

    // 1: Radar / spider chart
    let metrics = ["Accuracy", "Speed", "Memory", "Stability", "Scale"];
    let solver_a = [0.92, 0.74, 0.84, 0.88, 0.79];
    let solver_b = [0.78, 0.94, 0.72, 0.81, 0.90];
    fig.axes(1)
        .radar(
            &metrics,
            &[("Solver A", &solver_a), ("Solver B", &solver_b)],
            &RadarConfig::default(),
        )
        .title("Radar Benchmark")
        .legend(LegendLocation::UpperRight);

    // 2: Taylor diagram (Q1 with RMSD arcs and two model ensembles)
    let taylor_xy = |pairs: &[(f64, f64)]| -> (Vec<f64>, Vec<f64>) {
        let mut xs = Vec::with_capacity(pairs.len());
        let mut ys = Vec::with_capacity(pairs.len());
        for &(std_dev, corr) in pairs {
            let sin_t = (1.0 - corr * corr).max(0.0).sqrt();
            xs.push(std_dev * corr);
            ys.push(std_dev * sin_t);
        }
        (xs, ys)
    };
    let (ens_a_x, ens_a_y) = taylor_xy(&[(0.86, 0.92), (1.06, 0.88), (1.18, 0.82), (0.96, 0.96)]);
    let (ens_b_x, ens_b_y) = taylor_xy(&[(1.34, 0.74), (1.14, 0.68), (0.74, 0.80)]);
    {
        let mut ax = fig.axes(2);
        ax.spec_mut().projection = AxesProjection::Taylor {
            quadrant: 1,
            std_max: Some(1.6),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: Vec::new(),
            theta_unit: None,
            corr_label: None,
        };
        ax.scatter(&ens_a_x, &ens_a_y, Some("Ensemble A"))
            .scatter(&ens_b_x, &ens_b_y, Some("Ensemble B"))
            .title("Taylor Diagram")
            .xlabel("Standard Deviation")
            .legend(LegendLocation::UpperRight);
    }

    // 3: 3D surface + ridge curve
    let n = 15usize;
    let gx: Vec<f64> = (0..n)
        .map(|i| -2.4 + 4.8 * (i as f64) / ((n - 1) as f64))
        .collect();
    let gy = gx.clone();
    let mut gz = Vec::with_capacity(n * n);
    for &y in &gy {
        for &x in &gx {
            let r = x.hypot(y);
            gz.push((1.8 * r).cos() * (-0.22 * r * r).exp());
        }
    }
    let ridge_y = vec![0.0; n];
    let ridge_z: Vec<f64> = gx
        .iter()
        .map(|&x| (1.8 * x.abs()).cos() * (-0.22 * x * x).exp() + 0.04)
        .collect();
    fig.axes(3)
        .surface3d(&gx, &gy, &gz, n, n, "Viridis")
        .plot3d(&gx, &ridge_y, &ridge_z, Some("Ridge"))
        .projection_3d(Camera3D {
            elev_deg: 30.0,
            azim_deg: -50.0,
            ..Camera3D::default()
        })
        .title("3D Wave Surface");

    fig
}

#[allow(dead_code)]
fn build_broken_axis_insets_twins() -> Figure {
    let mut fig = subplots(1, 2);
    fig.size_in(9.6, 4.2)
        .dpi(100.0)
        .suptitle("Broken Axis, Insets & Twin-X")
        .abc("(a)")
        .share(ShareMode::None);

    // 0: Broken X-axis inset layout with labels, ticks, and split data segments
    make_clean_host(&mut fig, 0, "Broken X-Axis Insets");
    let left_id = fig.axes(0).inset([0.12, 0.16, 0.39, 0.74], false).id();
    let right_id = fig.axes(0).inset([0.55, 0.16, 0.41, 0.74], false).id();
    let segs = [AxisSegment::new(0.0, 12.0), AxisSegment::new(88.0, 100.0)];
    let mut bx = Vec::new();
    let mut by = Vec::new();
    for i in 0..=12 {
        let t = i as f64;
        bx.push(t);
        by.push(1.2 + 0.28 * t + 0.45 * (t * 0.7).sin());
    }
    for i in 0..=12 {
        let t = 88.0 + i as f64;
        bx.push(t);
        by.push(5.4 + 0.25 * (t - 88.0) + 0.35 * ((t - 88.0) * 0.8).cos());
    }
    let split = split_xy_into_segments(&bx, &by, &segs);
    fig.axes_by_id(left_id)
        .plot(&split[0].0, &split[0].1, Some("Early"))
        .scatter(&split[0].0, &split[0].1, None)
        .ylim(0.0, 10.0)
        .xlabel("Early (s)")
        .ylabel("Signal (mV)")
        .grid(true)
        .legend(LegendLocation::UpperLeft);
    fig.axes_by_id(right_id)
        .plot(&split[1].0, &split[1].1, Some("Late"))
        .scatter(&split[1].0, &split[1].1, None)
        .ylim(0.0, 10.0)
        .xlabel("Late (s)")
        .grid(true);
    fig.broken_x(&[left_id, right_id], &segs, 6.0, false)
        .expect("broken_x configuration");

    // 1: Twin-X + zoom inset + outer colorbar
    let t: Vec<f64> = (0..=100).map(|i| i as f64 * 0.1).collect();
    let v: Vec<f64> = t
        .iter()
        .map(|&x| 1.45 + 1.25 * (-0.22 * x).exp() * (2.3 * x).sin())
        .collect();
    let temp: Vec<f64> = t
        .iter()
        .map(|&x| 22.0 + 34.0 * (1.0 - (-0.30 * x).exp()))
        .collect();

    {
        let mut ax = fig.axes(1);
        ax.plot(&t, &v, Some("Voltage"))
            .xlim(0.0, 10.0)
            .ylim(0.0, 3.2)
            .xlabel("Time (s)")
            .ylabel("Voltage (V)")
            .title("Twin-X, Zoom Inset & Colorbar")
            .grid(true)
            .colorbar(Side::Right, "Viridis", 0.0, 3.2, Some("Scale"));

        {
            let mut twin = ax.twinx();
            twin.plot(&t, &temp, Some("Temp"))
                .ylim(18.0, 62.0)
                .ylabel("Temperature (C)");
            if let Some(plotato::SeriesSpec::Line { color, .. }) = twin.spec_mut().series.last_mut()
            {
                *color = Color::from_srgb_u8(0xd9, 0x5f, 0x02);
            }
        }

        let zoom_pts: Vec<(f64, f64)> = t
            .iter()
            .copied()
            .zip(v.iter().copied())
            .filter(|&(x, _)| (0.2..=2.4).contains(&x))
            .collect();
        let zx: Vec<f64> = zoom_pts.iter().map(|&(x, _)| x).collect();
        let zy: Vec<f64> = zoom_pts.iter().map(|&(_, y)| y).collect();
        let mut ins = ax.inset([0.50, 0.12, 0.43, 0.36], true);
        ins.plot(&zx, &zy, None)
            .xlim(0.3, 2.2)
            .ylim(1.1, 2.75)
            .grid(true);
    }

    fig
}

/// Full visual-regression snapshot suite: all 8 deterministic baseline suites plus
/// 2 extended suites (`polar_taylor_radar_3d` and `broken_axis_insets_twins`).
#[allow(dead_code)]
pub fn build_snapshot_cases() -> Vec<(&'static str, Figure)> {
    let mut cases = build_cases();
    cases.push(("polar_taylor_radar_3d", build_polar_taylor_radar_3d()));
    cases.push(("broken_axis_insets_twins", build_broken_axis_insets_twins()));
    cases
}
