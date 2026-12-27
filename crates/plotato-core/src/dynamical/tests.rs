use super::*;
use crate::spec::{AxesSpec, GridCell, PatchSpec, SeriesSpec};
use plotato_style::{LineStyle, MarkerShape, Theme};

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
fn stability_kind_parses_all_aliases_and_codes() {
    for s in ["stable", "SINK", "attractor", "node", "1", "true"] {
        assert_eq!(StabilityKind::from_name(s).unwrap(), StabilityKind::Stable);
    }
    for s in ["unstable", "Source", "repeller", "-1", "false"] {
        assert_eq!(
            StabilityKind::from_name(s).unwrap(),
            StabilityKind::Unstable
        );
    }
    for s in [
        "saddle",
        "half",
        "half-stable",
        "half_stable",
        "semi-stable",
        "semistable",
        "0",
    ] {
        assert_eq!(StabilityKind::from_name(s).unwrap(), StabilityKind::Saddle);
    }
    for s in [
        "bifurcation",
        "fold",
        "saddle-node",
        "saddle_node",
        "sn",
        "pitchfork",
        "pf",
        "hopf",
        "transcritical",
        "tc",
        "2",
    ] {
        assert_eq!(
            StabilityKind::from_name(s).unwrap(),
            StabilityKind::Bifurcation
        );
    }
    assert!(StabilityKind::from_name("bogus").is_err());

    assert_eq!(StabilityKind::from_code(1).unwrap(), StabilityKind::Stable);
    assert_eq!(
        StabilityKind::from_code(-1).unwrap(),
        StabilityKind::Unstable
    );
    assert_eq!(StabilityKind::from_code(0).unwrap(), StabilityKind::Saddle);
    assert_eq!(
        StabilityKind::from_code(2).unwrap(),
        StabilityKind::Bifurcation
    );
    assert!(StabilityKind::from_code(99).is_err());
}

#[test]
fn apply_fixed_points_emits_distinct_markers_and_labels() {
    let mut ax = test_axes();
    let theme = Theme::ultraplot();
    let pts = vec![
        FixedPoint::new(-1.0, 0.0, StabilityKind::Stable).with_label("Sink"),
        FixedPoint::new(0.0, 0.0, StabilityKind::Unstable).with_label("Source"),
        FixedPoint::new(1.0, 0.0, StabilityKind::Saddle).with_label("Saddle"),
        FixedPoint::new(2.0, 0.0, StabilityKind::Bifurcation).with_label("SN"),
    ];
    let cfg = FixedPointsConfig {
        show_legend: true,
        ..FixedPointsConfig::default()
    };
    apply_fixed_points(&mut ax, &pts, &cfg, &theme).expect("apply_fixed_points");

    // Stable (1) + Unstable (1) + Saddle (bg circle + half circle = 2) + Bifurcation (1) = 5
    assert_eq!(ax.series.len(), 5);
    assert_eq!(ax.annotations.len(), 4);

    let markers: Vec<MarkerShape> = ax
        .series
        .iter()
        .filter_map(|s| match s {
            SeriesSpec::Scatter { marker, .. } => Some(*marker),
            _ => None,
        })
        .collect();
    assert_eq!(
        markers,
        vec![
            MarkerShape::Circle,
            MarkerShape::Circle,
            MarkerShape::Circle,
            MarkerShape::HalfCircleLeft,
            MarkerShape::Diamond,
        ]
    );

    let labels: Vec<&str> = ax
        .series
        .iter()
        .filter_map(|s| match s {
            SeriesSpec::Scatter { label, .. } => label.as_deref(),
            _ => None,
        })
        .collect();
    assert_eq!(
        labels,
        vec!["Stable", "Unstable", "Saddle / half-stable", "Bifurcation"]
    );
}

#[test]
fn apply_bifurcation_splits_with_zero_gap_midpoint_and_deduplicates_legend() {
    let mut ax = test_axes();
    let theme = Theme::ultraplot();
    // Transcritical-like branch: stable -> unstable -> stable
    let x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let y = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let stable = [true, true, false, false, true, true];

    let transitions = apply_bifurcation(
        &mut ax,
        &x,
        &y,
        &stable,
        &BifurcationConfig::default(),
        &theme,
    )
    .expect("apply_bifurcation");

    assert_eq!(transitions.len(), 2);
    assert!((transitions[0].0 - 1.5).abs() < 1e-12);
    assert!((transitions[0].1 - 1.5).abs() < 1e-12);
    assert!((transitions[1].0 - 3.5).abs() < 1e-12);
    assert!((transitions[1].1 - 3.5).abs() < 1e-12);

    // 3 line runs + 1 bifurcation scatter
    assert_eq!(ax.series.len(), 4);
    let line_runs: Vec<(&[f64], LineStyle, Option<&str>)> = ax
        .series
        .iter()
        .filter_map(|s| match s {
            SeriesSpec::Line {
                x,
                linestyle,
                label,
                ..
            } => Some((x.as_slice(), *linestyle, label.as_deref())),
            _ => None,
        })
        .collect();
    assert_eq!(line_runs.len(), 3);
    // Zero-gap check: run 0 ends at 1.5, run 1 starts at 1.5 and ends at 3.5, run 2 starts at 3.5
    assert_eq!(*line_runs[0].0.last().unwrap(), 1.5);
    assert_eq!(line_runs[1].0[0], 1.5);
    assert_eq!(*line_runs[1].0.last().unwrap(), 3.5);
    assert_eq!(line_runs[2].0[0], 3.5);
    // Styles & deduplicated labels
    assert_eq!(line_runs[0].1, LineStyle::Solid);
    assert_eq!(line_runs[0].2, Some("Stable"));
    assert_eq!(line_runs[1].1, LineStyle::Dashed);
    assert_eq!(line_runs[1].2, Some("Unstable"));
    assert_eq!(line_runs[2].1, LineStyle::Solid);
    assert_eq!(line_runs[2].2, None);

    // Length mismatch rejected
    assert!(
        apply_bifurcation(
            &mut ax,
            &[0.0, 1.0],
            &[0.0],
            &[true, false],
            &BifurcationConfig::default(),
            &theme,
        )
        .is_err()
    );
}

#[test]
fn apply_trajectory_splits_nans_and_places_directional_arrows_and_endpoints() {
    let mut ax = test_axes();
    let theme = Theme::ultraplot();
    let x = [0.0, 1.0, 2.0, f64::NAN, 3.0, 4.0, 5.0];
    let y = [0.0, 1.0, 0.5, f64::NAN, 0.5, 1.5, 2.0];
    let cfg = TrajectoryConfig {
        n_arrows: 3,
        start_marker: true,
        end_marker: true,
        label: Some("Orbit".to_string()),
        ..TrajectoryConfig::default()
    };

    let n_arrows = apply_trajectory(&mut ax, &x, &y, &cfg, &theme).expect("apply_trajectory");
    assert_eq!(n_arrows, 3);
    assert_eq!(ax.patches.len(), 3);
    // 2 finite line segments + start scatter + end scatter = 4
    assert_eq!(ax.series.len(), 4);

    let line_labels: Vec<Option<&str>> = ax
        .series
        .iter()
        .filter_map(|s| match s {
            SeriesSpec::Line { label, .. } => Some(label.as_deref()),
            _ => None,
        })
        .collect();
    assert_eq!(line_labels, vec![Some("Orbit"), None]);

    // All arrows are shaftless (linewidth == 0.0)
    for p in &ax.patches {
        match p {
            PatchSpec::Arrow {
                linewidth, text, ..
            } => {
                assert_eq!(*linewidth, 0.0);
                assert!(text.is_none());
            }
            other => panic!("expected PatchSpec::Arrow, got {other:?}"),
        }
    }
}
