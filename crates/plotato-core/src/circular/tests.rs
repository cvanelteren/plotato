use super::*;
use crate::CoreError;
use crate::spec::{GridCell, PatchSpec, SeriesSpec};
use plotato_style::Theme;
use std::f64::consts::PI;

fn fresh_axes() -> AxesSpec {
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
fn chord_symmetric_and_directed_emit_arcs_ribbons_and_labels() {
    let theme = Theme::ultraplot();

    // Symmetric 3x3 matrix with a self-loop on node 0
    let mut ax_sym = fresh_axes();
    let sym = [
        2.0, 5.0, 3.0, //
        5.0, 0.0, 4.0, //
        3.0, 4.0, 0.0, //
    ];
    let layout = apply_chord(
        &mut ax_sym,
        &sym,
        3,
        &["North", "East", "West"],
        &ChordConfig::default(),
        &theme,
    )
    .expect("symmetric chord succeeds");

    assert!(layout.is_symmetric);
    assert_eq!(layout.sectors.len(), 3);
    // Pairs: (0,0), (0,1), (0,2), (1,2) => 4 ribbons
    assert_eq!(layout.chord_count, 4);
    // 4 ribbons + 3 outer arc polygons = 7 polygon patches
    assert_eq!(ax_sym.patches.len(), 7);
    assert_eq!(ax_sym.annotations.len(), 3);
    assert_eq!(ax_sym.config.aspect, Some(1.0));
    assert_eq!(ax_sym.config.spines, Some(no_spines()));
    assert_eq!(ax_sym.config.xticks, Some(Vec::new()));
    assert_eq!(ax_sym.config.yticks, Some(Vec::new()));
    let (xlo, xhi) = ax_sym.config.xlim.unwrap();
    let (ylo, yhi) = ax_sym.config.ylim.unwrap();
    assert!((xlo - ylo).abs() < 1e-12 && (xhi - yhi).abs() < 1e-12);

    // Total angular span + gaps sums to 2*pi
    let gap_rad = ChordConfig::default().gap_deg.to_radians();
    let sum_span: f64 = layout
        .sectors
        .iter()
        .map(|s| s.theta_start - s.theta_end)
        .sum();
    assert!((sum_span + 3.0 * gap_rad - 2.0 * PI).abs() < 1e-9);

    // Directed asymmetric 3x3 matrix with rotated radial labels
    let mut ax_dir = fresh_axes();
    let dir = [
        0.0, 6.0, 2.0, //
        1.0, 0.0, 5.0, //
        4.0, 0.0, 1.0, //
    ];
    let cfg_rot = ChordConfig {
        rotate_labels: true,
        gap_deg: 2.5,
        ..ChordConfig::default()
    };
    let dir_layout = apply_chord(&mut ax_dir, &dir, 3, &["A", "B", "C"], &cfg_rot, &theme)
        .expect("directed chord succeeds");
    assert!(!dir_layout.is_symmetric);
    assert_eq!(dir_layout.chord_count, 6);
    assert_eq!(ax_dir.patches.len(), 6 + 3);
    assert_eq!(ax_dir.annotations.len(), 3);
    // Upright rotation stays within [-90, 90]
    for ann in &ax_dir.annotations {
        assert!(
            ann.rotation_deg >= -90.0 - 1e-9 && ann.rotation_deg <= 90.0 + 1e-9,
            "rotation {} out of upright range",
            ann.rotation_deg
        );
    }
}

#[test]
fn chord_validation_catches_bad_dimensions_radii_and_negatives() {
    let theme = Theme::ultraplot();
    let mut ax = fresh_axes();

    // Wrong flat length
    assert!(matches!(
        apply_chord(
            &mut ax,
            &[1.0, 2.0, 3.0],
            2,
            &[],
            &ChordConfig::default(),
            &theme
        ),
        Err(CoreError::DataLengthMismatch(_))
    ));

    // Negative matrix entry
    assert!(matches!(
        apply_chord(
            &mut ax,
            &[0.0, -1.0, 1.0, 0.0],
            2,
            &[],
            &ChordConfig::default(),
            &theme
        ),
        Err(CoreError::InvalidSpec(_))
    ));

    // inner_radius >= radius
    let bad_cfg = ChordConfig {
        radius: 1.0,
        inner_radius: 1.0,
        ..ChordConfig::default()
    };
    assert!(matches!(
        apply_chord(&mut ax, &[0.0, 1.0, 1.0, 0.0], 2, &[], &bad_cfg, &theme),
        Err(CoreError::InvalidSpec(_))
    ));
}

#[test]
fn parallel_coords_normalized_and_curved_with_group_legends() {
    let theme = Theme::ultraplot();
    let cols = ["Sepal L", "Sepal W", "Petal L", "Petal W"];
    let r0 = [5.1, 3.5, 1.4, 0.2];
    let r1 = [4.9, 3.0, 1.4, 0.2];
    let r2 = [7.0, 3.2, 4.7, 1.4];
    let r3 = [6.3, 3.3, 6.0, 2.5];
    let rows: [&[f64]; 4] = [&r0, &r1, &r2, &r3];
    let gids = [0, 0, 1, 2];
    let glabels = ["Setosa", "Versicolor", "Virginica"];

    // Straight normalized
    let mut ax_norm = fresh_axes();
    let layout = apply_parallel_coords(
        &mut ax_norm,
        &cols,
        &rows,
        &gids,
        &glabels,
        &ParallelCoordsConfig::default(),
        &theme,
    )
    .expect("parallel_coords succeeds");

    assert_eq!(layout.column_bounds.len(), 4);
    assert!((layout.column_bounds[0].0 - 4.9).abs() < 1e-12);
    assert!((layout.column_bounds[0].1 - 7.0).abs() < 1e-12);
    assert_eq!(layout.curve_count, 4);
    assert_eq!(layout.group_count, 3);
    // 4 VLine rails
    assert_eq!(ax_norm.patches.len(), 4);
    assert!(
        ax_norm
            .patches
            .iter()
            .all(|p| matches!(p, PatchSpec::VLine { .. }))
    );
    // 2 bound annotations (min + max) per column = 8
    assert_eq!(ax_norm.annotations.len(), 8);
    // Column names on x-ticks
    assert_eq!(
        ax_norm.config.xticklabels.as_deref(),
        Some(
            &[
                "Sepal L".to_string(),
                "Sepal W".to_string(),
                "Petal L".to_string(),
                "Petal W".to_string()
            ][..]
        )
    );
    // Exactly 3 legend entries (one per class, no duplicate for group 0)
    assert_eq!(ax_norm.auto_legend_entries().len(), 3);

    // Check normalized y endpoints lie in [0, 1]
    for ser in &ax_norm.series {
        if let SeriesSpec::Line { y, .. } = ser {
            assert_eq!(y.len(), 4);
            assert!(y.iter().all(|&v| (-1e-12..=1.0 + 1e-12).contains(&v)));
        }
    }

    // Smooth curved + unnormalized shared scale
    let mut ax_curved = fresh_axes();
    let cfg_curved = ParallelCoordsConfig {
        normalize: false,
        curved: true,
        curve_steps: 12,
        ..ParallelCoordsConfig::default()
    };
    apply_parallel_coords(
        &mut ax_curved,
        &cols,
        &rows,
        &gids,
        &glabels,
        &cfg_curved,
        &theme,
    )
    .expect("curved parallel_coords succeeds");

    // 3 intervals * 12 steps + 1 = 37 samples per Catmull-Rom curve
    if let SeriesSpec::Line { x, y, .. } = &ax_curved.series[0] {
        assert_eq!(x.len(), 37);
        assert_eq!(y.len(), 37);
        // Passes exactly through each column data point
        assert!((y[0] - 5.1).abs() < 1e-12);
        assert!((y[12] - 3.5).abs() < 1e-12);
        assert!((y[24] - 1.4).abs() < 1e-12);
        assert!((y[36] - 0.2).abs() < 1e-12);
    } else {
        panic!("expected Line series");
    }
    // Unnormalized keeps left spine and yticks auto
    assert!(ax_curved.config.yticks.is_none());
    assert!(ax_curved.config.spines.unwrap().left);
}

#[test]
fn parallel_coords_validation_errors() {
    let theme = Theme::ultraplot();
    let mut ax = fresh_axes();
    let row = [1.0, 2.0];

    // Fewer than 2 columns
    assert!(matches!(
        apply_parallel_coords(
            &mut ax,
            &["OnlyOne"],
            &[],
            &[],
            &[],
            &ParallelCoordsConfig::default(),
            &theme
        ),
        Err(CoreError::InvalidSpec(_))
    ));

    // Mismatched row width
    assert!(matches!(
        apply_parallel_coords(
            &mut ax,
            &["A", "B", "C"],
            &[&row[..]],
            &[],
            &[],
            &ParallelCoordsConfig::default(),
            &theme
        ),
        Err(CoreError::DataLengthMismatch(_))
    ));

    // Mismatched group_ids length
    assert!(matches!(
        apply_parallel_coords(
            &mut ax,
            &["A", "B"],
            &[&row[..]],
            &[0, 1],
            &[],
            &ParallelCoordsConfig::default(),
            &theme
        ),
        Err(CoreError::DataLengthMismatch(_))
    ));
}

#[test]
fn radar_polygonal_and_circular_emit_grid_spokes_polygons_and_legend() {
    let theme = Theme::ultraplot();
    let axes_labels = ["Speed", "Power", "Range", "Accuracy", "Cost"];
    let s_a = [0.9, 0.7, 0.8, 0.85, 0.6];
    let s_b = [0.6, 0.95, 0.65, 0.75, 0.9];
    let series: [(&str, &[f64]); 2] = [("Model A", &s_a), ("Model B", &s_b)];

    // Default polygonal web with 4 rings
    let mut ax_poly = fresh_axes();
    let layout = apply_radar(
        &mut ax_poly,
        &axes_labels,
        &series,
        &RadarConfig::default(),
        &theme,
    )
    .expect("polygonal radar succeeds");

    assert_eq!(layout.angles_rad.len(), 5);
    assert_eq!(layout.series_count, 2);
    assert!((layout.r_lim.0 - 0.0).abs() < 1e-12);
    assert!((layout.r_lim.1 - 0.95).abs() < 1e-12);
    // 2 filled series polygons
    assert_eq!(ax_poly.patches.len(), 2);
    // 4 grid rings + 5 spokes + 2 series perimeters = 11 Line series
    assert_eq!(ax_poly.series.len(), 4 + 5 + 2);
    // 4 ring value labels + 5 spoke labels = 9 annotations
    assert_eq!(ax_poly.annotations.len(), 9);
    // 2 legend entries for Model A & Model B
    let entries = ax_poly.auto_legend_entries();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].label, "Model A");
    assert_eq!(entries[1].label, "Model B");
    // Clean hidden Cartesian chrome + equal aspect
    assert_eq!(ax_poly.config.aspect, Some(1.0));
    assert_eq!(ax_poly.config.spines, Some(no_spines()));
    assert_eq!(ax_poly.config.xticks, Some(Vec::new()));
    assert_eq!(ax_poly.config.yticks, Some(Vec::new()));

    // Circular rings + explicit r_lim + bg_color
    let mut ax_circ = fresh_axes();
    let cfg_circ = RadarConfig {
        n_rings: 5,
        circular: true,
        r_lim: Some((0.0, 1.0)),
        bg_color: Some(Color::from_srgb_u8(0xf4, 0xf6, 0xf9)),
        ..RadarConfig::default()
    };
    apply_radar(&mut ax_circ, &axes_labels, &series, &cfg_circ, &theme)
        .expect("circular radar succeeds");
    // 1 bg polygon + 2 series polygons = 3 patches
    assert_eq!(ax_circ.patches.len(), 3);
    // First ring has 97 circular points
    if let SeriesSpec::Line { x, .. } = &ax_circ.series[0] {
        assert_eq!(x.len(), 97);
    } else {
        panic!("expected circular ring Line");
    }
}

#[test]
fn radar_validation_errors() {
    let theme = Theme::ultraplot();
    let mut ax = fresh_axes();
    let v2 = [1.0, 2.0];
    let v3 = [1.0, 2.0, 3.0];

    // Fewer than 3 axes
    assert!(matches!(
        apply_radar(
            &mut ax,
            &["A", "B"],
            &[("S", &v2)],
            &RadarConfig::default(),
            &theme
        ),
        Err(CoreError::InvalidSpec(_))
    ));

    // Mismatched series length
    assert!(matches!(
        apply_radar(
            &mut ax,
            &["A", "B", "C", "D"],
            &[("S", &v3)],
            &RadarConfig::default(),
            &theme
        ),
        Err(CoreError::DataLengthMismatch(_))
    ));

    // Invalid r_lim
    let bad_cfg = RadarConfig {
        r_lim: Some((5.0, 2.0)),
        ..RadarConfig::default()
    };
    assert!(matches!(
        apply_radar(&mut ax, &["A", "B", "C"], &[("S", &v3)], &bad_cfg, &theme),
        Err(CoreError::InvalidSpec(_))
    ));
}
