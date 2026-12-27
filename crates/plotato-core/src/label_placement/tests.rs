use super::boxes::BoxProjector;
use super::*;
use crate::scale::ScaleKind;
use crate::spec::{AxesSpec, GridCell, PatchSpec};
use plotato_style::estimate_text_size;

#[allow(clippy::too_many_arguments)]
fn count_aabb_overlaps(
    placed: &[PlacedLabel],
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    xscale: &ScaleKind,
    yscale: &ScaleKind,
    plot_w_pt: f64,
    plot_h_pt: f64,
    cfg: &LabelPlacementConfig,
) -> usize {
    let proj = BoxProjector::new(
        x_bounds, y_bounds, xscale, yscale, false, false, plot_w_pt, plot_h_pt,
    )
    .unwrap();
    let boxes: Vec<(f64, f64, f64, f64)> = placed
        .iter()
        .map(|p| {
            let (cx, cy) = proj.to_pt(p.label_x, p.label_y).unwrap();
            let (tw, th) = estimate_text_size(&p.text, cfg.font_size, cfg.bold);
            let hw = 0.5 * tw + cfg.pad_pt;
            let hh = 0.5 * th + cfg.pad_pt;
            (cx - hw, cy - hh, cx + hw, cy + hh)
        })
        .collect();

    let mut overlaps = 0;
    for i in 0..boxes.len() {
        for j in (i + 1)..boxes.len() {
            let (ax0, ay0, ax1, ay1) = boxes[i];
            let (bx0, by0, bx1, by1) = boxes[j];
            if ax0 + 1e-3 < bx1 && bx0 + 1e-3 < ax1 && ay0 + 1e-3 < by1 && by0 + 1e-3 < ay1 {
                overlaps += 1;
            }
        }
    }
    overlaps
}

#[test]
fn dense_25_point_cluster_zero_overlaps_and_clamped() {
    let mut labels = Vec::with_capacity(25);
    for i in 0..25 {
        // Tightly clustered 5x5 grid around (0.5, 0.5)
        let gx = (i % 5) as f64;
        let gy = (i / 5) as f64;
        let x = 0.45 + 0.025 * gx;
        let y = 0.45 + 0.025 * gy;
        labels.push(LabelPlacementInput::new(x, y, format!("GENE{:02}", i + 1)));
    }
    let cfg = LabelPlacementConfig::default();
    let plot_w = 320.0;
    let plot_h = 240.0;
    let x_bounds = (0.0, 1.0);
    let y_bounds = (0.0, 1.0);

    let placed = place_labels_2d(
        &labels,
        &[],
        x_bounds,
        y_bounds,
        &ScaleKind::Linear,
        &ScaleKind::Linear,
        false,
        false,
        plot_w,
        plot_h,
        &cfg,
    );
    assert_eq!(placed.len(), 25);

    let overlaps = count_aabb_overlaps(
        &placed,
        x_bounds,
        y_bounds,
        &ScaleKind::Linear,
        &ScaleKind::Linear,
        plot_w,
        plot_h,
        &cfg,
    );
    assert_eq!(
        overlaps, 0,
        "expected ZERO AABB overlaps on 25-point cluster"
    );

    // Verify strict clamp-to-box bounds for every placed label AABB.
    let proj = BoxProjector::new(
        x_bounds,
        y_bounds,
        &ScaleKind::Linear,
        &ScaleKind::Linear,
        false,
        false,
        plot_w,
        plot_h,
    )
    .unwrap();
    for p in &placed {
        let (cx, cy) = proj.to_pt(p.label_x, p.label_y).unwrap();
        let (tw, th) = estimate_text_size(&p.text, cfg.font_size, cfg.bold);
        let hw = 0.5 * tw + cfg.pad_pt;
        let hh = 0.5 * th + cfg.pad_pt;
        assert!(
            cx - hw >= -1e-6 && cx + hw <= plot_w + 1e-6,
            "label {} X bounds [{}, {}] escaped [0, {}]",
            p.text,
            cx - hw,
            cx + hw,
            plot_w
        );
        assert!(
            cy - hh >= -1e-6 && cy + hh <= plot_h + 1e-6,
            "label {} Y bounds [{}, {}] escaped [0, {}]",
            p.text,
            cy - hh,
            cy + hh,
            plot_h
        );
    }
}

#[test]
fn identical_coincident_anchors_separate_deterministically() {
    let labels: Vec<LabelPlacementInput> = (0..12)
        .map(|i| LabelPlacementInput::new(5.0, 5.0, format!("P{i}")))
        .collect();
    let cfg = LabelPlacementConfig::default();

    let run1 = place_labels_2d(
        &labels,
        &[],
        (0.0, 10.0),
        (0.0, 10.0),
        &ScaleKind::Linear,
        &ScaleKind::Linear,
        false,
        false,
        260.0,
        200.0,
        &cfg,
    );
    let run2 = place_labels_2d(
        &labels,
        &[],
        (0.0, 10.0),
        (0.0, 10.0),
        &ScaleKind::Linear,
        &ScaleKind::Linear,
        false,
        false,
        260.0,
        200.0,
        &cfg,
    );

    // Bit-identical determinism
    assert_eq!(run1, run2);

    let overlaps = count_aabb_overlaps(
        &run1,
        (0.0, 10.0),
        (0.0, 10.0),
        &ScaleKind::Linear,
        &ScaleKind::Linear,
        260.0,
        200.0,
        &cfg,
    );
    assert_eq!(
        overlaps, 0,
        "coincident anchors must separate with zero overlaps"
    );
    assert!(run1.iter().any(|p| p.needs_arrow));
}

#[test]
fn log_and_symlog_scales_produce_valid_finite_non_overlapping_labels() {
    let labels = vec![
        LabelPlacementInput::new(10.0, 100.0, "Alpha"),
        LabelPlacementInput::new(11.0, 105.0, "Beta"),
        LabelPlacementInput::new(12.0, 110.0, "Gamma"),
        LabelPlacementInput::new(13.0, 108.0, "Delta"),
        LabelPlacementInput::new(10.5, 102.0, "Epsilon"),
    ];
    let cfg = LabelPlacementConfig::default();
    let log10 = ScaleKind::Log { base: 10.0 };
    let placed_log = place_labels_2d(
        &labels,
        &[],
        (1.0, 1000.0),
        (1.0, 10000.0),
        &log10,
        &log10,
        false,
        false,
        280.0,
        200.0,
        &cfg,
    );
    for p in &placed_log {
        assert!(p.label_x.is_finite() && p.label_x > 0.0);
        assert!(p.label_y.is_finite() && p.label_y > 0.0);
    }
    assert_eq!(
        count_aabb_overlaps(
            &placed_log,
            (1.0, 1000.0),
            (1.0, 10000.0),
            &log10,
            &log10,
            280.0,
            200.0,
            &cfg,
        ),
        0
    );

    let symlog = ScaleKind::Symlog {
        linthresh: 1.0,
        linscale: 1.0,
        base: 10.0,
    };
    let sym_labels = vec![
        LabelPlacementInput::new(-10.0, 0.0, "Neg"),
        LabelPlacementInput::new(-9.5, 0.2, "NearNeg"),
        LabelPlacementInput::new(0.0, 0.0, "Zero"),
        LabelPlacementInput::new(0.1, 0.1, "NearZero"),
        LabelPlacementInput::new(10.0, 0.0, "Pos"),
    ];
    let placed_sym = place_labels_2d(
        &sym_labels,
        &[],
        (-100.0, 100.0),
        (-10.0, 10.0),
        &symlog,
        &ScaleKind::Linear,
        false,
        false,
        280.0,
        200.0,
        &cfg,
    );
    for p in &placed_sym {
        assert!(p.label_x.is_finite() && p.label_y.is_finite());
    }
    assert_eq!(
        count_aabb_overlaps(
            &placed_sym,
            (-100.0, 100.0),
            (-10.0, 10.0),
            &symlog,
            &ScaleKind::Linear,
            280.0,
            200.0,
            &cfg,
        ),
        0
    );
}

#[test]
fn apply_adjust_text_emits_annotations_and_leader_arrows() {
    let mut ax = AxesSpec::new(
        0,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    );
    ax.add_scatter(
        vec![1.0, 1.02, 1.04, 1.06, 5.0],
        vec![2.0, 2.02, 2.04, 2.06, 5.0],
        Some("pts"),
        &plotato_style::Theme::default(),
    );
    let labels = vec![
        LabelPlacementInput::new(1.0, 2.0, "TP53"),
        LabelPlacementInput::new(1.02, 2.02, "BRCA1"),
        LabelPlacementInput::new(1.04, 2.04, "EGFR"),
        LabelPlacementInput::new(1.06, 2.06, "MYC"),
    ];
    let cfg = LabelPlacementConfig {
        draw_arrows: true,
        min_arrow_len_pt: 5.0,
        ..LabelPlacementConfig::default()
    };
    let placed = apply_adjust_text(&mut ax, &labels, &[], 300.0, 220.0, &cfg);
    assert_eq!(placed.len(), 4);
    assert_eq!(ax.annotations.len(), 4);
    let arrow_count = ax
        .patches
        .iter()
        .filter(|p| matches!(p, PatchSpec::Arrow { .. }))
        .count();
    assert!(
        arrow_count >= 2,
        "clustered labels should emit leader arrows"
    );
}

#[test]
fn unprojectable_log_anchors_are_filtered_1_to_1() {
    let labels = vec![
        LabelPlacementInput::new(-1.0, 2.0, "NegX"),
        LabelPlacementInput::new(0.0, 2.0, "ZeroX"),
        LabelPlacementInput::new(1.0, 2.0, "PosX"),
    ];
    let log10 = ScaleKind::Log { base: 10.0 };
    let cfg = LabelPlacementConfig::default();

    let placed = place_labels_2d(
        &labels,
        &[],
        (0.1, 100.0),
        (0.0, 10.0),
        &log10,
        &ScaleKind::Linear,
        false,
        false,
        260.0,
        180.0,
        &cfg,
    );
    assert_eq!(placed.len(), 1);
    assert_eq!(placed[0].text, "PosX");
    assert!(placed[0].label_x.is_finite() && placed[0].label_x > 0.0);

    let mut ax = AxesSpec::new(
        0,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    );
    ax.config.xscale = log10;
    ax.config.xlim = Some((0.1, 100.0));
    ax.config.ylim = Some((0.0, 10.0));
    let applied = apply_adjust_text_with_bounds(
        &mut ax,
        &labels,
        &[],
        (0.1, 100.0),
        (0.0, 10.0),
        260.0,
        180.0,
        &cfg,
    );
    assert_eq!(applied.len(), 1);
    assert_eq!(ax.annotations.len(), 1);
    assert_eq!(ax.annotations[0].text, "PosX");
}
