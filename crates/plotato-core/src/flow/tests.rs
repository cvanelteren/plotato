use super::*;
use crate::spec::{AxesSpec, GridCell, PatchSpec};
use plotato_style::{Color, Theme};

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
fn squarify_treemap_conserves_area_and_keeps_low_aspect_ratios() {
    let vals = [60.0, 30.0, 10.0];
    let rects = squarify_treemap(&vals, 0.0, 0.0, 1.0, 1.0);
    assert_eq!(rects.len(), 3);
    let total_area: f64 = rects.iter().map(|r| r.width * r.height).sum();
    assert!((total_area - 1.0).abs() < 1e-12, "area={total_area}");
    for r in &rects {
        assert!(r.x >= -1e-12 && r.x + r.width <= 1.0 + 1e-12);
        assert!(r.y >= -1e-12 && r.y + r.height <= 1.0 + 1e-12);
        let ratio = (r.width / r.height).max(r.height / r.width);
        assert!(ratio < 4.0, "unexpected aspect ratio {ratio}");
    }
}

#[test]
fn apply_treemap_emits_rects_and_auto_hides_tiny_label() {
    let mut ax = test_axes();
    let theme = Theme::ultraplot();
    let cfg = TreemapConfig {
        pad: 0.0,
        show_values: true,
        ..TreemapConfig::default()
    };
    let rects = apply_treemap(
        &mut ax,
        &["Core", "Cache", "IO", "VeryTinyHiddenLabel"],
        &[60.0, 28.0, 11.5, 0.5],
        &cfg,
        &theme,
    )
    .expect("apply_treemap");
    assert_eq!(rects.len(), 4);
    assert_eq!(ax.patches.len(), 4);
    assert!(ax.annotations.iter().any(|a| a.text.contains("Core")));
    assert!(
        !ax.annotations
            .iter()
            .any(|a| a.text.contains("VeryTinyHiddenLabel"))
    );

    // Negative values must be rejected
    let err = apply_treemap(&mut ax, &["A", "B"], &[1.0, -2.0], &cfg, &theme);
    assert!(err.is_err());
}

#[test]
fn sankey_layout_assigns_layers_and_rejects_cycles() {
    let flows = vec![
        SankeyFlow::new("Source", "MidA", 6.0),
        SankeyFlow::new("Source", "MidB", 4.0),
        SankeyFlow::new("MidA", "Sink", 5.0),
        SankeyFlow::new("MidB", "Sink", 4.0),
    ];
    let mut ax = test_axes();
    let theme = Theme::ultraplot();
    let cfg = SankeyConfig {
        show_flow_labels: true,
        show_values: true,
        ..SankeyConfig::default()
    };
    let layout = apply_sankey(&mut ax, &flows, &cfg, &theme).expect("apply_sankey");
    assert_eq!(layout.num_layers, 3);
    assert_eq!(layout.nodes.len(), 4);
    assert_eq!(layout.ribbons.len(), 4);
    // 4 ribbon polygons + 4 node rects = 8 patches
    assert_eq!(ax.patches.len(), 8);
    // 4 flow labels + 4 node labels = 8 annotations
    assert_eq!(ax.annotations.len(), 8);
    assert!(ax.annotations.iter().any(|a| a.text.contains("Source")));

    // Verify ribbon polygon has 2 * smooth_steps vertices
    assert_eq!(layout.ribbons[0].polygon.len(), 2 * cfg.smooth_steps);

    // Cycle must be rejected
    let cyclic = vec![
        SankeyFlow::new("A", "B", 1.0),
        SankeyFlow::new("B", "A", 1.0),
    ];
    assert!(compute_sankey_layout(&cyclic, &cfg, None, None).is_err());
}

#[test]
fn sankey_dark_theme_and_explicit_facecolor_label_contrast() {
    let flows = vec![
        SankeyFlow::new("Solar", "Grid", 6.0),
        SankeyFlow::new("Wind", "Grid", 4.0),
    ];
    let cfg = SankeyConfig {
        show_flow_labels: true,
        show_node_labels: true,
        ..SankeyConfig::default()
    };
    let dark_ink = Color::from_srgb_u8(0x1e, 0x20, 0x25);
    let light_ink = Color::from_srgb_u8(0xf6, 0xef, 0xe7);

    // 1. Default facecolor (None) on dark theme: annotations leave color=None so backends
    //    dynamically render using theme.label_color (never hardcoded dark #1e2025), and
    //    default node_edgecolor switches to a subtle light stroke.
    let mut ax_dark = test_axes();
    let dark_theme = Theme::dark();
    apply_sankey(&mut ax_dark, &flows, &cfg, &dark_theme).expect("dark sankey");
    assert!(!ax_dark.annotations.is_empty());
    for ann in &ax_dark.annotations {
        assert_eq!(ann.color, None);
        let resolved = ann.color.unwrap_or(dark_theme.label_color);
        assert_ne!(resolved, dark_ink);
        let luma = 0.2126 * resolved.r + 0.7152 * resolved.g + 0.0722 * resolved.b;
        assert!(
            luma > 0.6,
            "expected bright label on dark theme, luma={luma}"
        );
    }
    let node_edges: Vec<Color> = ax_dark
        .patches
        .iter()
        .filter_map(|p| match p {
            PatchSpec::Rect { edgecolor, .. } => *edgecolor,
            _ => None,
        })
        .collect();
    assert!(!node_edges.is_empty());
    for ec in node_edges {
        assert_ne!(ec, dark_ink);
        let luma = 0.2126 * ec.r + 0.7152 * ec.g + 0.0722 * ec.b;
        assert!(luma > 0.6, "expected light node stroke on dark theme");
    }

    // 2. Even if applied with a light theme first and switched to dark later, color=None
    //    resolves dynamically to dark_theme.label_color.
    let mut ax_deferred = test_axes();
    apply_sankey(&mut ax_deferred, &flows, &cfg, &Theme::ultraplot()).expect("light sankey");
    for ann in &ax_deferred.annotations {
        assert_eq!(ann.color, None);
        assert_eq!(
            ann.color.unwrap_or(dark_theme.label_color),
            dark_theme.label_color
        );
    }

    // 3. Explicit dark axes facecolor overrides theme and emits crisp light ink (#f6efe7).
    let mut ax_explicit_dark = test_axes();
    ax_explicit_dark.config.facecolor = Some(Color::from_srgb_u8(0x10, 0x12, 0x18));
    apply_sankey(&mut ax_explicit_dark, &flows, &cfg, &Theme::ultraplot())
        .expect("explicit dark bg");
    for ann in &ax_explicit_dark.annotations {
        assert_eq!(ann.color, Some(light_ink));
    }

    // 4. Explicit light axes facecolor on dark theme emits crisp dark ink (#1e2025).
    let mut ax_explicit_light = test_axes();
    ax_explicit_light.config.facecolor = Some(Color::WHITE);
    apply_sankey(&mut ax_explicit_light, &flows, &cfg, &dark_theme).expect("explicit light bg");
    for ann in &ax_explicit_light.annotations {
        assert_eq!(ann.color, Some(dark_ink));
    }
}

#[test]
fn curved_quiver_rk2_and_rk4_handle_rotation_field_and_nans() {
    let n = 12usize;
    let xg: Vec<f64> = (0..n)
        .map(|i| -2.0 + 4.0 * (i as f64) / ((n - 1) as f64))
        .collect();
    let yg = xg.clone();
    let mut u = vec![0.0; n * n];
    let mut v = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            u[r * n + c] = -yg[r];
            v[r * n + c] = xg[c];
        }
    }
    // Inject a NaN hole in the center
    u[6 * n + 6] = f64::NAN;
    v[6 * n + 6] = f64::NAN;

    let cfg_rk4 = CurvedQuiverConfig {
        grains: Some((6, 6)),
        integrator: IntegratorKind::Rk4,
        colormap: Some("Viridis".to_string()),
        ..CurvedQuiverConfig::default()
    };
    let mut ax = test_axes();
    let theme = Theme::ultraplot();
    let res4 = apply_curved_quiver(&mut ax, &xg, &yg, &u, &v, &cfg_rk4, &theme)
        .expect("RK4 curved_quiver");
    assert!(!res4.trajectories.is_empty());
    assert_eq!(ax.series.len(), res4.trajectories.len());
    assert_eq!(ax.patches.len(), res4.trajectories.len());
    for traj in &res4.trajectories {
        assert!(traj.x.len() >= 2);
        assert!(traj.x.iter().all(|v| v.is_finite()));
        assert!(traj.y.iter().all(|v| v.is_finite()));
    }

    // RK2 mode also produces finite smooth trajectories
    let cfg_rk2 = CurvedQuiverConfig {
        grains: Some((5, 5)),
        integrator: IntegratorKind::Rk2,
        uniform_length: true,
        ..CurvedQuiverConfig::default()
    };
    let res2 = compute_curved_quiver(&xg, &yg, &u, &v, &cfg_rk2).expect("RK2 curved_quiver");
    assert!(!res2.trajectories.is_empty());
    for traj in &res2.trajectories {
        assert!(traj.x.len() >= 2);
        assert!(traj.x.iter().all(|v| v.is_finite()));
    }
}
