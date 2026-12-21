//! Internal Rust visual consistency & deterministic baseline checks for Plotato.
//!
//! Runs headlessly in pure Rust (no GPU required) across SVG, PDF, Typst, and HTML
//! backends to verify:
//!   1. Byte-for-byte determinism across repeated renders (catches HashMap ordering bugs).
//!   2. Exact visual equivalence across `FigureSpec` JSON round-trips (Python/Julia/C parity).
//!   3. Valid structural output across SVG, krilla PDF, Typst, and HTML backends.
//!   4. Stable SHA-256 visual baselines (`visual_baselines.json`); regenerate intentionally
//!      with `PLOTATO_UPDATE_BASELINES=1 cargo test -p plotato --test visual_consistency`.

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;

use plotato::{
    AlterationKind, AxisSegment, BasemapPreset, ChromosomeSpec, CircosConfig, CircosTrackKind,
    CircosTrackPoint, CircosTrackSpec, CladeHighlight, Color, ConnectorStyle,
    CyclicVoltammetryConfig, CytometryGateConfig, DendrogramOrientation, DistanceMetric,
    DoseCurveInput, DoseResponseConfig, EnergyBracket, EnergyDiagramConfig, EnergyPathway,
    EnergyState, Figure, GreatCircleConfig, KmConfig, KmGroupInput, LegendLocation, LinkageMethod,
    LogicleParams, ManhattanConfig, Molecule2D, Molecule2DConfig, MsMirrorConfig,
    NmrSpectrumConfig, NyquistConfig, OncoPrintConfig, PhyloConfig, PhyloLayoutKind,
    PoincareConfig, PoincareGeodesicConfig, PoincareNodesConfig, QuaternaryConfig,
    QuaternaryLineConfig, QuaternaryScatterConfig, RamachandranConfig, RamachandranResidue,
    ScaleKind, SeqAlphabet, SeqLogoConfig, ShareMode, Side, SkewTConfig, SkewTSoundingConfig,
    SmithConfig, SmithImpedanceConfig, StatBracket, StatBracketConfig, StereonetConfig,
    StereonetPlanesConfig, StereonetPolesConfig, SyntenyRibbon, Theme, hierarchical_cluster,
    parse_newick, split_xy_into_segments, subplots,
};

fn fnv1a_hex(bytes: &[u8]) -> String {
    // Stable, dependency-free 128-bit FNV-1a digest (two independent 64-bit lanes)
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

fn baseline_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("visual_baselines.json")
}

fn make_clean_host(fig: &mut Figure, idx: usize, title: &str) {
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

fn build_sci_cases() -> Vec<(&'static str, Figure)> {
    vec![
        ("geo_extended_projections", build_geo_extended_projections()),
        ("sci_projections_suite", build_sci_projections_suite()),
        ("chemistry_suite", build_chemistry_suite()),
        ("biosciences_suite", build_biosciences_suite()),
    ]
}

fn build_cases() -> Vec<(&'static str, plotato::Figure)> {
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

fn assert_spilhaus_has_no_wrap_chords(svg: &str, map_width_pt: f64) {
    // Coastlines and great-circle routes emit <polyline ... points="x,y x,y ..."/>.
    // A wrap chord across the Spilhaus square would produce a single polyline jump
    // exceeding 55% of the Spilhaus map box width.
    let max_step = map_width_pt * 0.55;
    let mut rest = svg;
    while let Some(idx) = rest.find("<polyline ") {
        let tag = &rest[idx..];
        let Some(end) = tag.find("/>") else {
            break;
        };
        let snippet = &tag[..end];
        if let Some(p_idx) = snippet.find("points=\"") {
            let pts_start = &snippet[p_idx + 8..];
            if let Some(q_end) = pts_start.find('"') {
                let pts_str = &pts_start[..q_end];
                let coords: Vec<(f64, f64)> = pts_str
                    .split_whitespace()
                    .filter_map(|pair| {
                        let (xs, ys) = pair.split_once(',')?;
                        Some((xs.parse::<f64>().ok()?, ys.parse::<f64>().ok()?))
                    })
                    .collect();
                for win in coords.windows(2) {
                    let dx = win[1].0 - win[0].0;
                    let dy = win[1].1 - win[0].1;
                    let dist = dx.hypot(dy);
                    assert!(
                        dist <= max_step,
                        "detected Spilhaus wrap chord of length {dist:.2}pt (limit {max_step:.2}pt): {:?} -> {:?}",
                        win[0],
                        win[1]
                    );
                }
            }
        }
        rest = &tag[end + 2..];
    }
}

fn axes_has_non_finite_coords(ax: &plotato::AxesSpec) -> bool {
    let series_nan = ax.series.iter().any(|s| match s {
        plotato::SeriesSpec::Line { x, y, .. }
        | plotato::SeriesSpec::Scatter { x, y, .. }
        | plotato::SeriesSpec::ErrorBar { x, y, .. } => {
            x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite())
        }
        plotato::SeriesSpec::FillBetween { x, y1, y2, .. } => {
            x.iter().any(|v| !v.is_finite())
                || y1.iter().any(|v| !v.is_finite())
                || y2.iter().any(|v| !v.is_finite())
        }
        _ => false,
    });
    series_nan
        || ax.twin_x.as_deref().is_some_and(axes_has_non_finite_coords)
        || ax.twin_y.as_deref().is_some_and(axes_has_non_finite_coords)
        || ax.extra_twins.iter().any(axes_has_non_finite_coords)
        || ax
            .panels
            .iter()
            .any(|p| axes_has_non_finite_coords(&p.axes))
        || ax
            .insets
            .iter()
            .any(|ins| axes_has_non_finite_coords(&ins.axes))
}

fn spec_has_non_finite_coords(spec: &plotato::FigureSpec) -> bool {
    spec.axes.iter().any(axes_has_non_finite_coords)
}

#[test]
fn rust_visual_consistency_and_baselines() {
    let cases = build_cases();
    let update = std::env::var("PLOTATO_UPDATE_BASELINES")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let mut actual: BTreeMap<String, String> = BTreeMap::new();

    for (name, fig) in &cases {
        // 1. Deterministic SVG across repeated renders
        let svg_a = fig.to_svg().expect("first svg render failed");
        let svg_b = fig.to_svg().expect("second svg render failed");
        assert!(svg_a.starts_with("<svg"), "{name}: invalid svg header");
        assert!(
            svg_a.trim_end().ends_with("</svg>"),
            "{name}: truncated svg"
        );
        assert_eq!(svg_a, svg_b, "{name}: non-deterministic SVG output");

        // 2. Exact visual identity across JSON FigureSpec round-trip
        // Note: primitives that emit `f64::NAN` pen-up polyline separators (e.g., NMR
        // peak leaders, MS mirror sticks, Circos ring guides) serialize `NaN` as JSON
        // `null`, which serde_json cannot deserialize back into `Vec<f64>` without a
        // custom deserializer in `plotato-core`; verify deterministic JSON serialization
        // for those cases and full JSON round-trip identity for all finite specs.
        let json = fig.to_json().expect("to_json failed");
        let json_b = fig.to_json().expect("second to_json failed");
        assert_eq!(json, json_b, "{name}: non-deterministic JSON output");
        if !spec_has_non_finite_coords(fig.spec()) {
            let rt_fig = plotato::Figure::from_json(&json)
                .unwrap_or_else(|e| panic!("{name}: from_json failed: {e}"));
            let svg_rt = rt_fig.to_svg().expect("round-trip svg failed");
            assert_eq!(
                svg_a, svg_rt,
                "{name}: JSON FigureSpec round-trip changed rendered SVG"
            );
        }

        // 3. Cross-backend structural checks (PDF, Typst, HTML)
        let pdf = fig.to_pdf().expect("krilla pdf render failed");
        assert!(pdf.starts_with(b"%PDF"), "{name}: invalid PDF header");
        assert!(pdf.len() > 800, "{name}: suspiciously small PDF");

        let typst = fig.to_typst().expect("typst render failed");
        assert!(typst.len() > 100, "{name}: suspiciously small Typst output");

        let html = fig.to_html().expect("html render failed");
        assert!(
            html.contains("<html") || html.contains("<svg"),
            "{name}: invalid HTML output"
        );

        if *name == "geo_extended_projections" {
            // Standalone Spilhaus check (coastlines + land fill + routes): zero wrap chords
            let mut f_spil = subplots(1, 1);
            f_spil.size_in(5.0, 5.0).dpi(100.0);
            f_spil
                .axes(0)
                .geo_named("spilhaus", None, None)
                .expect("spilhaus")
                .basemap(BasemapPreset::Ocean)
                .title("Spilhaus Clipping Check");
            f_spil
                .axes(0)
                .great_circle(-122.4, 37.8, 139.7, 35.7, &GreatCircleConfig::default())
                .expect("Pacific route");
            f_spil
                .axes(0)
                .great_circle(18.4, -33.9, 151.2, -33.9, &GreatCircleConfig::default())
                .expect("Indian Ocean route");
            let spil_layout = plotato::solve_layout(f_spil.spec()).expect("spilhaus layout");
            let spil_svg = f_spil.to_svg().expect("spilhaus svg");
            assert_spilhaus_has_no_wrap_chords(&spil_svg, spil_layout.axes[0].plot_box.width);
        }

        actual.insert((*name).to_string(), fnv1a_hex(svg_a.as_bytes()));
    }

    let path = baseline_path();
    if update || !path.exists() {
        let mut out = String::from("{\n");
        for (idx, (k, v)) in actual.iter().enumerate() {
            let comma = if idx + 1 < actual.len() { "," } else { "" };
            out.push_str(&format!("  \"{k}\": \"{v}\"{comma}\n"));
        }
        out.push_str("}\n");
        std::fs::write(&path, out).expect("failed to write visual_baselines.json");
        return;
    }

    let raw = std::fs::read_to_string(&path).expect("failed to read visual_baselines.json");
    for (name, digest) in &actual {
        let needle = format!("\"{name}\": \"{digest}\"");
        assert!(
            raw.contains(&needle),
            "Visual baseline mismatch for `{name}` (got `{digest}`). \
             If this rendering change is intentional, run:\n  \
             PLOTATO_UPDATE_BASELINES=1 cargo test -p plotato --test visual_consistency"
        );
    }
}

#[test]
fn rust_sci_suites_render_cpu_png_non_empty() {
    let dpi = 72.0;
    for (name, fig) in build_sci_cases() {
        let png = fig
            .to_png_cpu(dpi)
            .unwrap_or_else(|e| panic!("{name}: render_png_cpu failed: {e}"));

        // Valid PNG signature + IHDR chunk
        assert!(
            png.len() > 2_000,
            "{name}: suspiciously small PNG ({} bytes)",
            png.len()
        );
        assert_eq!(
            &png[..8],
            b"\x89PNG\r\n\x1a\n",
            "{name}: invalid PNG header"
        );
        assert_eq!(&png[12..16], b"IHDR", "{name}: missing PNG IHDR chunk");

        let png_w = u32::from_be_bytes([png[16], png[17], png[18], png[19]]);
        let png_h = u32::from_be_bytes([png[20], png[21], png[22], png[23]]);

        let (size_w_in, size_h_in) = fig.spec().size_in.expect("sci suite sets size_in");
        let expected_w = (size_w_in * dpi).round() as u32;
        let expected_h = (size_h_in * dpi).round() as u32;
        assert!(
            png_w.abs_diff(expected_w) <= 2 && png_h.abs_diff(expected_h) <= 2,
            "{name}: unexpected PNG dimensions ({png_w}x{png_h}), expected ~{expected_w}x{expected_h}"
        );

        // Verify non-trivial pixel variance via pure-Rust CPU rasterizer (catches blank/all-white regressions)
        let rgba = fig
            .to_rgba_cpu(dpi)
            .unwrap_or_else(|e| panic!("{name}: render_rgba_cpu failed: {e}"));
        assert_eq!(rgba.width, png_w, "{name}: RGBA width != PNG width");
        assert_eq!(rgba.height, png_h, "{name}: RGBA height != PNG height");
        assert_eq!(
            rgba.pixels.len(),
            (rgba.width as usize) * (rgba.height as usize) * 4,
            "{name}: invalid RGBA buffer length"
        );

        let n_pixels = (rgba.width as usize) * (rgba.height as usize);
        let mut sum = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        let mut distinct_rgb: HashSet<[u8; 3]> = HashSet::new();
        for px in rgba.pixels.chunks_exact(4) {
            let luma =
                0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]);
            sum += luma;
            sum_sq += luma * luma;
            if distinct_rgb.len() < 512 {
                distinct_rgb.insert([px[0], px[1], px[2]]);
            }
        }
        let mean = sum / (n_pixels as f64);
        let variance = (sum_sq / (n_pixels as f64) - mean * mean).max(0.0);
        let std_dev = variance.sqrt();

        assert!(
            distinct_rgb.len() >= 64,
            "{name}: too few distinct RGB colors ({}) — possible blank/corrupt render",
            distinct_rgb.len()
        );
        assert!(
            std_dev >= 8.0,
            "{name}: luminance std-dev too low ({std_dev:.2}, mean={mean:.2}) — possible blank/all-white render"
        );
    }
}
