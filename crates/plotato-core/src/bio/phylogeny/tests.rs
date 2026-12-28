use super::newick::MAX_NEWICK_DEPTH;
use super::topology::radial_text_alignment;
use super::*;
use crate::spec::FigureSpec;
use crate::spec::{AxesSpec, PatchSpec, SeriesSpec};
use plotato_style::{Color, FontWeight, LineStyle, TextAlign, Theme};
use std::collections::HashMap;

fn make_axes() -> (AxesSpec, Theme) {
    let fig = FigureSpec::subplots(1, 1);
    let theme = fig.theme.clone();
    (fig.axes.into_iter().next().unwrap(), theme)
}

#[test]
fn parse_nested_newick_with_branch_lengths() {
    let nwk = "((Human:0.12, Chimp:0.10):0.08, (Gorilla:0.14, Orangutan:0.25):0.05);";
    let tree = parse_newick(nwk).expect("valid nested Newick");
    assert_eq!(tree.leaf_count(), 4);
    assert_eq!(tree.nodes[tree.root].children.len(), 2);
    assert!(tree.nodes[tree.root].parent.is_none());

    let human_id = tree.node_by_name("Human").expect("Human tip");
    assert!(tree.nodes[human_id].is_leaf());
    assert!((tree.nodes[human_id].branch_length.unwrap() - 0.12).abs() < 1e-12);
    let parent_id = tree.nodes[human_id].parent.expect("parent of Human");
    assert!((tree.nodes[parent_id].branch_length.unwrap() - 0.08).abs() < 1e-12);
}

#[test]
fn parse_polytomy_and_scientific_notation() {
    let nwk = "(A:1e-3, B:2.5E-2, C:0.04, (D:0.01, E:0.02, F:0.03):0.05);";
    let tree = parse_newick(nwk).expect("valid polytomy");
    assert_eq!(tree.nodes[tree.root].children.len(), 4);
    assert_eq!(tree.leaf_count(), 6);

    let a_id = tree.node_by_name("A").unwrap();
    assert!((tree.nodes[a_id].branch_length.unwrap() - 1e-3).abs() < 1e-12);

    let d_id = tree.node_by_name("D").unwrap();
    let inner = tree.nodes[d_id].parent.unwrap();
    assert_eq!(tree.nodes[inner].children.len(), 3);
}

#[test]
fn parse_bootstrap_support_and_named_internal_clades() {
    let nwk = "((A:0.1,B:0.2)95:0.12, (C:0.15,D:0.18)0.92:0.09, (E:0.1,F:0.1)CladeX:0.05)100;";
    let tree = parse_newick(nwk).expect("valid bootstrap Newick");
    assert_eq!(tree.nodes[tree.root].support, Some(100.0));
    assert!(tree.nodes[tree.root].name.is_none());

    let a_parent = tree.nodes[tree.node_by_name("A").unwrap()].parent.unwrap();
    assert_eq!(tree.nodes[a_parent].support, Some(95.0));
    assert!((tree.nodes[a_parent].branch_length.unwrap() - 0.12).abs() < 1e-12);

    let c_parent = tree.nodes[tree.node_by_name("C").unwrap()].parent.unwrap();
    assert!((tree.nodes[c_parent].support.unwrap() - 0.92).abs() < 1e-12);

    let clade_x = tree.node_by_name("CladeX").expect("named internal clade");
    assert!(!tree.nodes[clade_x].is_leaf());
    assert!(tree.nodes[clade_x].support.is_none());
}

#[test]
fn parse_quoted_labels_comments_whitespace_and_numeric_leaves() {
    let nwk = "  \n [root comment] ( 'Homo sapiens' : 0.12 , 'Pan ''chimp'' troglodytes' : 0.10 , \"Gorilla gorilla\" : 0.15 , 42 : 0.20 ) '95' : 0.05 ; \n ";
    let tree = parse_newick(nwk).expect("valid quoted Newick");
    assert!(tree.node_by_name("Homo sapiens").is_some());
    assert!(tree.node_by_name("Pan 'chimp' troglodytes").is_some());
    assert!(tree.node_by_name("Gorilla gorilla").is_some());

    // Numeric leaf label stays a leaf name (never bootstrap support).
    let leaf_42 = tree.node_by_name("42").expect("numeric leaf name");
    assert!(tree.nodes[leaf_42].is_leaf());
    assert!(tree.nodes[leaf_42].support.is_none());

    // Quoted numeric internal label stays an explicit clade name.
    assert_eq!(tree.nodes[tree.root].name.as_deref(), Some("95"));
    assert!(tree.nodes[tree.root].support.is_none());

    // Optional trailing semicolon works too.
    let no_semi = parse_newick("(A:0.1, B:0.2)").expect("optional semicolon");
    assert_eq!(no_semi.leaf_count(), 2);
}

#[test]
fn parse_newick_rejects_malformed_inputs() {
    let bad_cases = [
        "",
        "   \t\n ",
        ";",
        "();",
        "(A,B;",
        "(A,B));",
        "A,B;",
        "(A,,B);",
        "(A,);",
        "(,A);",
        "('unclosed:0.1,B:0.2);",
        "(\"unclosed:0.1,B:0.2);",
        "(A:abc,B:0.2);",
        "(A:,B:0.2);",
        "(A:NaN,B:0.2);",
        "(A:inf,B:0.2);",
        "(A:0.1:0.2,B:0.3);",
        "(A,B);(C,D);",
        "(A,B) [unclosed comment;",
    ];
    for bad in bad_cases {
        let res = parse_newick(bad);
        assert!(
            res.is_err(),
            "expected error for malformed Newick {bad:?}, got {res:?}"
        );
    }
}

#[test]
fn apply_rectangular_layout_with_support_and_highlights() {
    let nwk = "((A:0.2, B:0.3)95:0.25, ((C:0.15, D:0.20)40:0.15, E:0.35)88:0.20);";
    let tree = parse_newick(nwk).unwrap();
    let (mut ax, theme) = make_axes();

    let cfg = PhyloConfig {
        layout: PhyloLayoutKind::Rectangular,
        min_support: 70.0,
        clade_highlights: vec![
            CladeHighlight::new(
                vec!["C".to_string(), "D".to_string(), "E".to_string()],
                Color::from_srgb_u8(0x2a, 0x9d, 0x8f),
            )
            .with_label("Clade II"),
        ],
        ..PhyloConfig::default()
    };

    let tips = apply_phylo_tree(&mut ax, &tree, &cfg, &theme).expect("rectangular layout");
    assert_eq!(tips.len(), 5);
    ax.validate().expect("axes valid");

    // All tip y-coordinates should be distinct integers in 0..5.
    let mut ys: Vec<i64> = tips.iter().map(|(_, _, y)| y.round() as i64).collect();
    ys.sort_unstable();
    assert_eq!(ys, vec![0, 1, 2, 3, 4]);

    // Tip x-coordinates reflect cumulative branch lengths.
    let tip_map: HashMap<&str, (f64, f64)> = tips
        .iter()
        .map(|(n, x, y)| (n.as_str(), (*x, *y)))
        .collect();
    assert!((tip_map["A"].0 - 0.45).abs() < 1e-9);
    assert!((tip_map["B"].0 - 0.55).abs() < 1e-9);
    assert!((tip_map["D"].0 - 0.55).abs() < 1e-9);
    assert!((tip_map["E"].0 - 0.55).abs() < 1e-9);

    // Support badges: 95 and 88 >= 70.0 should appear; 40 < 70.0 should NOT appear.
    let ann_texts: Vec<&str> = ax.annotations.iter().map(|a| a.text.as_str()).collect();
    assert!(ann_texts.contains(&"95"));
    assert!(ann_texts.contains(&"88"));
    assert!(!ann_texts.contains(&"40"));
    assert!(ann_texts.contains(&"Clade II"));

    // Clade highlight emitted a Rect patch.
    assert!(
        ax.patches
            .iter()
            .any(|p| matches!(p, PatchSpec::Rect { .. })),
        "expected rectangular clade highlight patch"
    );

    // Zero NaNs anywhere: JSON serialization round-trips cleanly.
    let json = serde_json::to_string(&ax).expect("serialize axes");
    let _roundtrip: AxesSpec = serde_json::from_str(&json).expect("deserialize axes");
}

#[test]
fn apply_cladogram_aligns_all_tips_at_equal_depth() {
    let nwk = "((A:0.05, (B:0.1, C:0.9)92:0.2)85:0.1, D:0.2);";
    let tree = parse_newick(nwk).unwrap();
    let (mut ax, theme) = make_axes();

    let cfg = PhyloConfig {
        layout: PhyloLayoutKind::Cladogram,
        ladderize: false,
        ..PhyloConfig::default()
    };

    let tips = apply_phylo_tree(&mut ax, &tree, &cfg, &theme).expect("cladogram layout");
    assert_eq!(tips.len(), 4);
    ax.validate().expect("axes valid");

    // All tips share the exact same x coordinate (depth = tree height = 3.0).
    let first_x = tips[0].1;
    assert!((first_x - 3.0).abs() < 1e-9);
    for (name, x, _) in &tips {
        assert!(
            (x - first_x).abs() < 1e-9,
            "cladogram tip {name} has x={x}, expected {first_x}"
        );
    }

    // With ladderize=false, leaf order matches Newick order top-to-bottom.
    let names: Vec<&str> = tips.iter().map(|(n, _, _)| n.as_str()).collect();
    assert_eq!(names, vec!["A", "B", "C", "D"]);
}

#[test]
fn apply_circular_layout_emits_arcs_spokes_wedges_and_upright_labels() {
    let nwk = "((A:0.3, B:0.3)98:0.2, (C:0.25, D:0.35)91:0.2, (E:0.4, F:0.4)85:0.1);";
    let tree = parse_newick(nwk).unwrap();
    let (mut ax, theme) = make_axes();

    let cfg = PhyloConfig {
        layout: PhyloLayoutKind::Circular,
        clade_highlights: vec![
            CladeHighlight::new(
                vec!["A".to_string(), "B".to_string()],
                Color::from_srgb_u8(0xe7, 0x6f, 0x51),
            )
            .with_label("Group 1"),
        ],
        ..PhyloConfig::default()
    };

    let tips = apply_phylo_tree(&mut ax, &tree, &cfg, &theme).expect("circular layout");
    assert_eq!(tips.len(), 6);
    ax.validate().expect("axes valid");
    assert_eq!(ax.config.aspect, Some(1.0));

    // Tips lie at positive radii <= 1.0.
    for (name, x, y) in &tips {
        let r = x.hypot(*y);
        assert!(
            r > 0.1 && r <= 1.0 + 1e-9,
            "circular tip {name} radius {r} out of expected range"
        );
    }

    // Clade highlight emitted a Polygon wedge.
    assert!(
        ax.patches
            .iter()
            .any(|p| matches!(p, PatchSpec::Polygon { .. })),
        "expected circular wedge Polygon patch"
    );

    // Multi-point concentric arcs were emitted alongside radial spokes.
    let has_arc = ax.series.iter().any(|s| match s {
        SeriesSpec::Line { x, .. } => x.len() >= 8,
        _ => false,
    });
    assert!(has_arc, "expected smooth sampled circular arcs");

    // All tip label rotations remain upright in [-90, 90] degrees.
    for ann in &ax.annotations {
        assert!(
            (-90.0..=90.0).contains(&ann.rotation_deg),
            "label {:?} rotation {} outside upright range [-90, 90]",
            ann.text,
            ann.rotation_deg
        );
    }
}

#[test]
fn handles_single_leaf_branchless_and_invalid_inputs_gracefully() {
    let single = parse_newick("SoloTaxon;").unwrap();
    for layout in [
        PhyloLayoutKind::Rectangular,
        PhyloLayoutKind::Cladogram,
        PhyloLayoutKind::Circular,
    ] {
        let (mut ax, theme) = make_axes();
        let cfg = PhyloConfig {
            layout,
            ..PhyloConfig::default()
        };
        let tips = apply_phylo_tree(&mut ax, &single, &cfg, &theme).unwrap();
        assert_eq!(tips.len(), 1);
        assert_eq!(tips[0].0, "SoloTaxon");
        assert!(tips[0].1.is_finite() && tips[0].2.is_finite());
        ax.validate().unwrap();
    }

    // Non-finite or invalid branch_width returns an informative error.
    let (mut ax, theme) = make_axes();
    let bad_cfg = PhyloConfig {
        branch_width: f64::NAN,
        ..PhyloConfig::default()
    };
    assert!(apply_phylo_tree(&mut ax, &single, &bad_cfg, &theme).is_err());

    // Manually constructed tree with cycle fails validation cleanly.
    let cyclic = PhyloTree {
        nodes: vec![
            PhyloNode {
                id: 0,
                name: None,
                branch_length: None,
                support: None,
                children: vec![1],
                parent: None,
            },
            PhyloNode {
                id: 1,
                name: None,
                branch_length: None,
                support: None,
                children: vec![0],
                parent: Some(0),
            },
        ],
        root: 0,
    };
    assert!(apply_phylo_tree(&mut ax, &cyclic, &PhyloConfig::default(), &theme).is_err());
}

#[test]
fn clade_highlight_by_named_internal_node_and_aligned_leaders() {
    let nwk = "((Alpha:0.1, Beta:0.4)CladeA:0.2, (Gamma:0.25, Delta:0.3)CladeB:0.15);";
    let tree = parse_newick(nwk).unwrap();
    let (mut ax, theme) = make_axes();

    assert_eq!(
        PhyloLayoutKind::from_name("rectangular").unwrap(),
        PhyloLayoutKind::Rectangular
    );
    assert_eq!(
        PhyloLayoutKind::from_name("cladogram").unwrap(),
        PhyloLayoutKind::Cladogram
    );
    assert_eq!(
        PhyloLayoutKind::from_name("circular").unwrap(),
        PhyloLayoutKind::Circular
    );
    assert!(PhyloLayoutKind::from_name("unknown").is_err());

    let cfg = PhyloConfig {
        layout: PhyloLayoutKind::Rectangular,
        align_tip_labels: true,
        clade_highlights: vec![CladeHighlight::new(
            vec!["CladeA".to_string()],
            Color::from_srgb_u8(0x3a, 0x86, 0xff),
        )],
        ..PhyloConfig::default()
    };

    let tips = apply_phylo_tree(&mut ax, &tree, &cfg, &theme).unwrap();
    assert_eq!(tips.len(), 4);
    assert_eq!(ax.patches.len(), 1);
    assert!(
        ax.series.iter().any(|s| matches!(
            s,
            SeriesSpec::Line {
                linestyle: LineStyle::Dotted,
                ..
            }
        )),
        "expected dotted tip alignment leader lines"
    );
    ax.validate().unwrap();
}

#[test]
fn radial_text_alignment_keeps_all_angles_upright_including_270_deg() {
    // Screen Y-down CW rotation convention (matching SVG `rotate`).
    let cases = [
        (0.0_f64, TextAlign::Left, 0.0_f64),
        (45.0, TextAlign::Left, -45.0),
        (90.0, TextAlign::Left, -90.0),
        (135.0, TextAlign::Right, 45.0),
        (180.0, TextAlign::Right, 0.0),
        (225.0, TextAlign::Right, -45.0),
        (270.0, TextAlign::Left, 90.0),
        (-90.0, TextAlign::Left, 90.0),
        (315.0, TextAlign::Left, 45.0),
        (360.0, TextAlign::Left, 0.0),
    ];
    for (deg, expected_align, expected_rot) in cases {
        let (align, rot) = radial_text_alignment(deg.to_radians());
        assert_eq!(align, expected_align, "wrong align at {deg} deg");
        assert!(
            (rot - expected_rot).abs() < 1e-9,
            "wrong rotation at {deg} deg: got {rot}, expected {expected_rot}"
        );
        assert!(
            (-90.0..=90.0).contains(&rot),
            "rotation {rot} at {deg} deg outside [-90, 90]"
        );
    }

    // Tiny negative angle that rem_euclid maps to 360.0 stays upright at 0.0.
    let (align_eps, rot_eps) = radial_text_alignment(-1e-18_f64);
    assert_eq!(align_eps, TextAlign::Left);
    assert!((-90.0..=90.0).contains(&rot_eps));

    // Non-finite input falls back cleanly.
    assert_eq!(radial_text_alignment(f64::NAN), (TextAlign::Left, 0.0));

    // End-to-end circular layouts where tips and clade labels land exactly on 270 deg.
    let tree4 = parse_newick("((A:0.2, B:0.2):0.2, (C:0.2, D:0.2):0.2);").unwrap();
    let (mut ax4, theme4) = make_axes();
    let cfg4 = PhyloConfig {
        layout: PhyloLayoutKind::Circular,
        ladderize: false,
        circular_start_deg: 90.0,
        circular_span_deg: 360.0,
        clade_highlights: vec![
            CladeHighlight::new(vec!["C".to_string()], Color::from_srgb_u8(0x2a, 0x9d, 0x8f))
                .with_label("SouthClade"),
        ],
        ..PhyloConfig::default()
    };
    apply_phylo_tree(&mut ax4, &tree4, &cfg4, &theme4).unwrap();
    ax4.validate().unwrap();
    let c_ann = ax4
        .annotations
        .iter()
        .find(|a| a.text == "C" && a.font_weight != FontWeight::Bold)
        .unwrap();
    assert_eq!(c_ann.align, TextAlign::Left);
    assert!((c_ann.rotation_deg - 90.0).abs() < 1e-9);
    // Curved clade label emits per-character upright glyphs along the outer arc.
    let curved_chars: String = ax4
        .annotations
        .iter()
        .filter(|a| a.font_weight == FontWeight::Bold)
        .map(|a| a.text.as_str())
        .collect();
    assert_eq!(curved_chars, "SouthClade");
    for ann in &ax4.annotations {
        assert!(
            (-90.0..=90.0).contains(&ann.rotation_deg),
            "annotation {:?} rotation {} outside [-90, 90]",
            ann.text,
            ann.rotation_deg
        );
    }

    // 2-leaf 180-deg span starting at 90 deg puts second leaf directly at 270 deg.
    let tree2 = parse_newick("(North:0.3, South:0.3);").unwrap();
    let (mut ax2, theme2) = make_axes();
    let cfg2 = PhyloConfig {
        layout: PhyloLayoutKind::Circular,
        ladderize: false,
        circular_start_deg: 90.0,
        circular_span_deg: 180.0,
        ..PhyloConfig::default()
    };
    apply_phylo_tree(&mut ax2, &tree2, &cfg2, &theme2).unwrap();
    ax2.validate().unwrap();
    let north = ax2.annotations.iter().find(|a| a.text == "North").unwrap();
    let south = ax2.annotations.iter().find(|a| a.text == "South").unwrap();
    assert_eq!(north.align, TextAlign::Left);
    assert!((north.rotation_deg - (-90.0)).abs() < 1e-9);
    assert_eq!(south.align, TextAlign::Left);
    assert!((south.rotation_deg - 90.0).abs() < 1e-9);
}

#[test]
fn parse_deeply_nested_newick_iteratively_on_small_stack() {
    // 256 KiB stack would immediately overflow with recursive parsing at depth 4096.
    let handle = std::thread::Builder::new()
        .name("phylo-deep-newick".to_string())
        .stack_size(256 * 1024)
        .spawn(|| {
            let mut at_limit = String::with_capacity(MAX_NEWICK_DEPTH * 2 + 20);
            for _ in 0..MAX_NEWICK_DEPTH {
                at_limit.push('(');
            }
            at_limit.push_str("DeepLeaf:0.5");
            for _ in 0..MAX_NEWICK_DEPTH {
                at_limit.push(')');
            }
            at_limit.push(';');

            let tree = parse_newick(&at_limit).expect("depth == MAX_NEWICK_DEPTH succeeds");
            assert_eq!(tree.nodes.len(), MAX_NEWICK_DEPTH + 1);
            assert_eq!(tree.leaf_count(), 1);
            let leaf = tree.node_by_name("DeepLeaf").expect("DeepLeaf found");
            assert!(tree.nodes[leaf].is_leaf());
            assert!((tree.nodes[leaf].branch_length.unwrap() - 0.5).abs() < 1e-12);

            let over_limit = format!("({at_limit}");
            // Replace trailing ';' with ');' so nesting depth is MAX_NEWICK_DEPTH + 1.
            let over_limit = format!("{});", &over_limit[..over_limit.len() - 1]);
            let err =
                parse_newick(&over_limit).expect_err("depth == MAX_NEWICK_DEPTH + 1 must fail");
            assert!(
                err.to_string().contains(&MAX_NEWICK_DEPTH.to_string()),
                "unexpected error message: {err}"
            );
        })
        .expect("spawn small-stack thread");

    handle.join().expect("small-stack thread should not panic");
}

#[test]
fn parse_newick_lexer_edge_cases_whitespace_escapes_and_negative_lengths() {
    // 1. Unquoted internal whitespace is rejected, while quoted/underscored/trailing spaces work.
    for bad_ws in [
        "(Homo sapiens:0.1, B:0.2);",
        "Homo sapiens;",
        "((A:0.1, B:0.2)Clade One:0.1, C:0.2);",
        "(A\tB:0.1, C:0.2);",
        "(Homo\u{00A0}sapiens:0.1, B:0.2);",
    ] {
        assert!(
            parse_newick(bad_ws).is_err(),
            "expected error for unquoted whitespace in {bad_ws:?}"
        );
    }
    let valid_ws = parse_newick("( Homo_sapiens : 0.1 , 'Homo sapiens' [note] : 0.2 ) ;")
        .expect("quoted spaces, underscores, and token-separating whitespace are valid");
    assert!(valid_ws.node_by_name("Homo_sapiens").is_some());
    assert!(valid_ws.node_by_name("Homo sapiens").is_some());

    // 2. Single-quoted labels support both '' and \' / \\ escapes (matching double quotes).
    let escaped = parse_newick(
        r#"('Pan \'chimp\' troglodytes':0.1, 'dir\\leaf':0.2, 'end\\':0.3, 'Pan ''bonobo''':0.4, "a""b" : 0.5, "a\"b\\c" : 0.6);"#,
    )
    .expect("single- and double-quoted escapes should parse");
    assert!(escaped.node_by_name("Pan 'chimp' troglodytes").is_some());
    assert!(escaped.node_by_name(r"dir\leaf").is_some());
    assert!(escaped.node_by_name(r"end\").is_some());
    assert!(escaped.node_by_name("Pan 'bonobo'").is_some());
    assert!(escaped.node_by_name(r#"a"b"#).is_some());
    assert!(escaped.node_by_name(r#"a"b\c"#).is_some());
    assert!(parse_newick(r"('unterminated\':0.1, B:0.2);").is_err());

    // 3. Negative branch lengths are rejected instead of silently clamped; zero is allowed.
    for bad_neg in [
        "(A:-0.5, B:0.2);",
        "(A:-1e-6, B:0.2);",
        "((A:0.1, B:0.2):-0.05, C:0.3);",
    ] {
        assert!(
            parse_newick(bad_neg).is_err(),
            "expected error for negative branch length in {bad_neg:?}"
        );
    }
    let zero_bl = parse_newick("(A:0.0, B:0);").expect("zero branch lengths are valid");
    assert_eq!(
        zero_bl.nodes[zero_bl.node_by_name("A").unwrap()].branch_length,
        Some(0.0)
    );
    assert_eq!(
        zero_bl.nodes[zero_bl.node_by_name("B").unwrap()].branch_length,
        Some(0.0)
    );
}

#[test]
fn clade_highlight_requires_all_queried_tips_to_match() {
    let nwk = "((Alpha:0.1, Beta:0.2)CladeA:0.15, (Gamma:0.25, Delta:0.3)CladeB:0.1);";
    let tree = parse_newick(nwk).unwrap();
    let (mut ax, theme) = make_axes();

    let cfg = PhyloConfig {
        layout: PhyloLayoutKind::Rectangular,
        clade_highlights: vec![
            // Partially unmatched multi-tip query must be ignored (not fall back to Alpha).
            CladeHighlight::new(
                vec!["Alpha".to_string(), "TypoTaxon".to_string()],
                Color::from_srgb_u8(0xe7, 0x6f, 0x51),
            )
            .with_label("PartialInvalid"),
            // Fully matched multi-tip query resolves CladeB cleanly.
            CladeHighlight::new(
                vec!["Gamma".to_string(), "Delta".to_string()],
                Color::from_srgb_u8(0x2a, 0x9d, 0x8f),
            )
            .with_label("ValidCladeB"),
        ],
        ..PhyloConfig::default()
    };

    apply_phylo_tree(&mut ax, &tree, &cfg, &theme).unwrap();
    ax.validate().unwrap();

    let rects: Vec<_> = ax
        .patches
        .iter()
        .filter(|p| matches!(p, PatchSpec::Rect { .. }))
        .collect();
    assert_eq!(
        rects.len(),
        1,
        "only fully matched clade highlight should render"
    );

    let ann_texts: Vec<&str> = ax.annotations.iter().map(|a| a.text.as_str()).collect();
    assert!(!ann_texts.contains(&"PartialInvalid"));
    assert!(ann_texts.contains(&"ValidCladeB"));
}
