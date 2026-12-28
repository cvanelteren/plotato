use super::*;
use crate::CoreError;
use crate::scale::ScaleKind;
use crate::sci_proj::test_axes as make_axes;
use plotato_style::{Color, LineStyle, SpineVisibility, Theme};

fn dist3(p: [f64; 3], q: [f64; 3]) -> f64 {
    let dx = p[0] - q[0];
    let dy = p[1] - q[1];
    let dz = p[2] - q[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[test]
fn vertex_mapping_is_unit_edge_regular_tetrahedron_centered_at_origin() {
    let pure = [
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ];
    let mut pts = [[0.0_f64; 3]; 4];
    for (idx, &(a, b, c, d)) in pure.iter().enumerate() {
        let p = barycentric4_to_3d(a, b, c, d);
        pts[idx] = p;
        for k in 0..3 {
            assert!(
                (p[k] - TET_VERTICES[idx][k]).abs() < 1e-12,
                "vertex {idx} axis {k}: got {}, expected {}",
                p[k],
                TET_VERTICES[idx][k]
            );
        }
        // All vertices are equidistant from the origin (circumradius = sqrt(3/8)).
        let r = dist3(p, [0.0, 0.0, 0.0]);
        assert!(
            (r - TET_CIRCUMRADIUS).abs() < 1e-12,
            "vertex {idx} radius {r} != {TET_CIRCUMRADIUS}"
        );
        // Round-trip back to barycentric coordinates.
        let rt = cartesian3d_to_barycentric4(p);
        let expected = [a, b, c, d];
        for k in 0..4 {
            assert!(
                (rt[k] - expected[k]).abs() < 1e-12,
                "roundtrip vertex {idx} comp {k}: got {}, expected {}",
                rt[k],
                expected[k]
            );
        }
    }

    // All 6 pairwise edge lengths must equal exactly 1.0.
    for &(i, j) in &TET_EDGES {
        let len = dist3(pts[i], pts[j]);
        assert!((len - 1.0).abs() < 1e-12, "edge ({i},{j}) length = {len}");
    }

    // Centroid (0.25, 0.25, 0.25, 0.25) maps to the origin.
    let centroid = barycentric4_to_3d(0.25, 0.25, 0.25, 0.25);
    assert!(dist3(centroid, [0.0, 0.0, 0.0]) < 1e-12);
}

#[test]
fn normalization_invariance_and_edge_cases() {
    let base = barycentric4_to_3d(0.15, 0.25, 0.35, 0.25);
    for scale in [100.0, 1000.0, 0.01, 7.5] {
        let scaled = barycentric4_to_3d(0.15 * scale, 0.25 * scale, 0.35 * scale, 0.25 * scale);
        assert!(
            dist3(base, scaled) < 1e-12,
            "scale={scale} broke normalization invariance"
        );
    }

    // Round-trip on an arbitrary interior composition.
    let rt = cartesian3d_to_barycentric4(base);
    assert!((rt[0] - 0.15).abs() < 1e-12);
    assert!((rt[1] - 0.25).abs() < 1e-12);
    assert!((rt[2] - 0.35).abs() < 1e-12);
    assert!((rt[3] - 0.25).abs() < 1e-12);

    // Zero sum falls back safely to origin without NaN.
    let z = barycentric4_to_3d(0.0, 0.0, 0.0, 0.0);
    assert_eq!(z, [0.0, 0.0, 0.0]);

    // Non-finite input propagates NaN cleanly without panicking.
    let nan_pt = barycentric4_to_3d(f64::NAN, 0.3, 0.3, 0.4);
    assert!(nan_pt.iter().all(|v| v.is_nan()));
    let inf_pt = barycentric4_to_3d(f64::INFINITY, 0.3, 0.3, 0.4);
    assert!(inf_pt.iter().all(|v| v.is_nan()));
}

#[test]
fn orthographic_projection_is_orthonormal_and_pole_safe() {
    let p = [0.23, -0.41, 0.19];
    let norm_sq = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];

    for &(azim, elev) in &[
        (-45.0, 20.0),
        (-90.0, 0.0),
        (35.0, 90.0),
        (120.0, -90.0),
        (180.0, -30.0),
        (f64::NAN, f64::INFINITY),
    ] {
        let ([u, v], depth) = project_tet_3d(p, azim, elev);
        assert!(u.is_finite() && v.is_finite() && depth.is_finite());
        let proj_norm_sq = u * u + v * v + depth * depth;
        assert!(
            (proj_norm_sq - norm_sq).abs() < 1e-12,
            "norm not preserved at azim={azim}, elev={elev}"
        );
    }

    // Looking straight from -Y toward +Y (azim=-90, elev=0): +X -> +u, +Z -> +v, -Y -> +depth.
    let ([u, v], depth) = project_tet_3d([1.0, -2.0, 3.0], -90.0, 0.0);
    assert!((u - 1.0).abs() < 1e-12);
    assert!((v - 3.0).abs() < 1e-12);
    assert!((depth - 2.0).abs() < 1e-12);
}

#[test]
fn frame_classifies_back_and_front_edges_and_emits_valid_spec() {
    let mut ax = make_axes();
    let theme = Theme::ultraplot();
    let cfg = QuaternaryConfig {
        labels: [
            "Fe".to_string(),
            "Cr".to_string(),
            "Ni".to_string(),
            "Mo".to_string(),
        ],
        ..QuaternaryConfig::default()
    };

    apply_quaternary_frame(&mut ax, &cfg, &theme);
    ax.validate().expect("frame should produce valid AxesSpec");

    assert_eq!(ax.config.aspect, Some(1.0));
    assert_eq!(ax.config.grid_x, Some(false));
    assert_eq!(ax.config.grid_y, Some(false));
    assert_eq!(
        ax.config.spines,
        Some(SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        })
    );
    assert_eq!(ax.annotations.len(), 4);
    assert!(ax.annotations.iter().any(|a| a.text == "Fe"));
    assert!(ax.annotations.iter().any(|a| a.text == "Mo"));

    // At default (-45, 20), edge A-C (0, 2) is occluded (dashed) and the other 5 are solid.
    let classified = classify_tet_edges(cfg.azim_deg, cfg.elev_deg);
    let back_count = classified.iter().filter(|&&(_, _, b)| b).count();
    let front_count = classified.iter().filter(|&&(_, _, b)| !b).count();
    assert_eq!(back_count, 1);
    assert_eq!(front_count, 5);
    assert!(
        classified
            .iter()
            .any(|&(i, j, b)| ((i == 0 && j == 2) || (i == 2 && j == 0)) && b)
    );

    let dashed_edges = ax
        .series
        .iter()
        .filter(|s| {
            matches!(
                s,
                SeriesSpec::Line {
                    linestyle: LineStyle::Dashed,
                    zorder: 4,
                    ..
                }
            )
        })
        .count();
    let solid_edges = ax
        .series
        .iter()
        .filter(|s| {
            matches!(
                s,
                SeriesSpec::Line {
                    linestyle: LineStyle::Solid,
                    zorder: 6,
                    ..
                }
            )
        })
        .count();
    assert_eq!(dashed_edges, 1);
    assert_eq!(solid_edges, 5);

    // From directly below (elev=-80), all 3 edges touching apex D are dashed.
    let below = classify_tet_edges(-45.0, -80.0);
    let below_back: Vec<(usize, usize)> = below
        .iter()
        .filter(|&&(_, _, b)| b)
        .map(|&(i, j, _)| (i, j))
        .collect();
    assert_eq!(below_back.len(), 3);
    assert!(below_back.iter().all(|&(i, j)| i == 3 || j == 3));
}

#[test]
fn scatter_sorts_points_back_to_front_and_emits_drop_lines() {
    let mut ax = make_axes();
    let theme = Theme::ultraplot();

    // Vertices B (closest at azim=-45, elev=20), D (middle-front), A (middle-back), C (farthest).
    let a = [0.0, 0.0, 1.0, 0.0, f64::NAN];
    let b = [1.0, 0.0, 0.0, 0.0, 0.5];
    let c = [0.0, 0.0, 0.0, 1.0, 0.25];
    let d = [0.0, 1.0, 0.0, 0.0, 0.25];
    let c_values = vec![10.0, 20.0, 30.0, 40.0, 50.0];
    let sizes = vec![16.0, 25.0, 36.0, 49.0, 64.0];

    let cfg = QuaternaryScatterConfig {
        c_values: Some(c_values),
        colormap: Some("viridis".to_string()),
        sizes: Some(sizes),
        drop_lines: true,
        label: Some("Samples".to_string()),
        ..QuaternaryScatterConfig::default()
    };

    let plotted = apply_quaternary_scatter(&mut ax, &a, &b, &c, &d, &cfg, &theme)
        .expect("scatter should succeed");
    assert_eq!(plotted, 4, "NaN row should be skipped cleanly");
    ax.validate()
        .expect("scatter should produce valid AxesSpec");

    // Only vertex D (index 1, z = TET_APEX_Z) is strictly above the base plane -> 1 drop-line.
    let drop_lines = ax
        .series
        .iter()
        .filter(|s| matches!(s, SeriesSpec::Line { zorder: 11, .. }))
        .count();
    assert_eq!(drop_lines, 1);

    // Verify scatter points, sizes, and c_values are sorted in strict ascending depth order:
    // C (40.0, depth ~ -0.454) -> A (30.0, depth ~ -0.208) -> D (20.0, depth ~ +0.209) -> B (10.0, depth ~ +0.457).
    let scatter = ax
        .series
        .iter()
        .find(|s| matches!(s, SeriesSpec::Scatter { .. }))
        .expect("expected scatter series");
    if let SeriesSpec::Scatter {
        x,
        y,
        sizes: s_out,
        c_values: Some(cv_out),
        ..
    } = scatter
    {
        assert_eq!(x.len(), 4);
        assert_eq!(y.len(), 4);
        assert_eq!(cv_out, &[40.0, 30.0, 20.0, 10.0]);
        assert_eq!(s_out, &[49.0, 36.0, 25.0, 16.0]);

        // Confirm each projected coordinate matches its expected vertex in sorted order.
        let expected_order = [2usize, 0, 3, 1];
        for (slot, &v_idx) in expected_order.iter().enumerate() {
            let (exy, _) = project_tet_3d(TET_VERTICES[v_idx], DEFAULT_AZIM_DEG, DEFAULT_ELEV_DEG);
            assert!((x[slot] - exy[0]).abs() < 1e-12);
            assert!((y[slot] - exy[1]).abs() < 1e-12);
        }
    } else {
        panic!("expected Scatter with c_values");
    }
}

#[test]
fn line_splits_on_nan_and_validates_inputs() {
    let mut ax = make_axes();
    let theme = Theme::ultraplot();

    let a = [1.0, 0.5, f64::NAN, 0.2, 0.0];
    let b = [0.0, 0.5, 0.5, 0.3, 0.2];
    let c = [0.0, 0.0, 0.5, 0.3, 0.3];
    let d = [0.0, 0.0, 0.0, 0.2, 0.5];

    let cfg = QuaternaryLineConfig {
        label: Some("Reaction path".to_string()),
        ..QuaternaryLineConfig::default()
    };

    let n =
        apply_quaternary_line(&mut ax, &a, &b, &c, &d, &cfg, &theme).expect("line should succeed");
    assert_eq!(n, 4);
    assert_eq!(ax.series.len(), 2, "NaN should split path into 2 segments");
    ax.validate().expect("line should produce valid AxesSpec");

    // Label must appear only once (on first segment) to avoid duplicate legend entries.
    let labeled_count = ax
        .series
        .iter()
        .filter(|s| matches!(s, SeriesSpec::Line { label: Some(_), .. }))
        .count();
    assert_eq!(labeled_count, 1);

    // Length mismatch returns a clean CoreError rather than panicking.
    let err = apply_quaternary_line(&mut ax, &[1.0], &[0.0, 0.0], &[0.0], &[0.0], &cfg, &theme);
    assert!(matches!(err, Err(CoreError::DataLengthMismatch(_))));

    // Empty slices succeed gracefully with 0 emitted series.
    let before = ax.series.len();
    let empty = apply_quaternary_line(&mut ax, &[], &[], &[], &[], &cfg, &theme)
        .expect("empty line should succeed");
    assert_eq!(empty, 0);
    assert_eq!(ax.series.len(), before);
}

#[test]
fn edge_on_face_nan_alpha_small_pad_and_colormapped_drop_lines() {
    let theme = Theme::ultraplot();

    // 1. Edge-on base face at elev_deg = 0 must not emit collapsed 1D gridlines,
    //    and frame resets pre-existing inverted/log axes and keeps labels inside xlim/ylim.
    let mut ax = make_axes();
    ax.config.xscale = ScaleKind::Log { base: 10.0 };
    ax.config.yscale = ScaleKind::Log { base: 10.0 };
    ax.config.invert_x = true;
    ax.config.invert_y = true;

    let cfg = QuaternaryConfig {
        azim_deg: -45.0,
        elev_deg: 0.0,
        grid_steps: 4,
        pad_frac: 0.05,
        back_edge_alpha: f32::NAN,
        grid_alpha: f32::NAN,
        ..QuaternaryConfig::default()
    };
    apply_quaternary_frame(&mut ax, &cfg, &theme);
    ax.validate().expect("NaN alpha sanitized");

    assert_eq!(ax.config.xscale, ScaleKind::Linear);
    assert_eq!(ax.config.yscale, ScaleKind::Linear);
    assert!(!ax.config.invert_x);
    assert!(!ax.config.invert_y);

    // At elev = 0, vertex D has depth == 0, so base face is edge-on and skipped.
    // Only faces whose opposite vertex has depth > 1e-9 emit gridlines:
    // count strictly positive depths among the 4 vertices.
    let positive_depth_faces = TET_VERTICES
        .iter()
        .filter(|&&v| project_tet_3d(v, -45.0, 0.0).1 > 1e-9)
        .count();
    let expected_grid_lines = positive_depth_faces * (cfg.grid_steps - 1) * 3;
    let actual_grid_lines = ax
        .series
        .iter()
        .filter(|s| matches!(s, SeriesSpec::Line { zorder: 2, .. }))
        .count();
    assert_eq!(actual_grid_lines, expected_grid_lines);

    // Labels stay strictly inside xlim/ylim even at minimum pad_frac = 0.05.
    let (x0, x1) = ax.config.xlim.expect("xlim set");
    let (y0, y1) = ax.config.ylim.expect("ylim set");
    for ann in &ax.annotations {
        assert!(
            ann.x >= x0 && ann.x <= x1 && ann.y >= y0 && ann.y <= y1,
            "label {:?} at ({}, {}) fell outside bounds ({x0}..{x1}, {y0}..{y1})",
            ann.text,
            ann.x,
            ann.y
        );
    }

    // 2. Colormapped scatter does not pull a cycle color for default drop_lines,
    //    and NaN scatter/drop/line alphas are sanitized.
    let mut ax2 = make_axes();
    let sc_cfg = QuaternaryScatterConfig {
        c_values: Some(vec![1.0, 2.0]),
        colormap: Some("viridis".to_string()),
        drop_lines: true,
        alpha: f32::NAN,
        drop_line_alpha: f32::NAN,
        ..QuaternaryScatterConfig::default()
    };
    apply_quaternary_scatter(
        &mut ax2,
        &[0.1, 0.2],
        &[0.2, 0.2],
        &[0.2, 0.1],
        &[0.5, 0.5],
        &sc_cfg,
        &theme,
    )
    .unwrap();
    let drop_line_colors: Vec<Color> = ax2
        .series
        .iter()
        .filter_map(|s| match s {
            SeriesSpec::Line {
                color,
                alpha,
                zorder: 11,
                ..
            } => {
                assert!(alpha.is_finite());
                Some(*color)
            }
            _ => None,
        })
        .collect();
    assert_eq!(drop_line_colors.len(), 2);
    assert!(drop_line_colors.iter().all(|&c| c == theme.axes_edgecolor));

    apply_quaternary_line(
        &mut ax2,
        &[0.5, 0.2],
        &[0.5, 0.3],
        &[0.0, 0.3],
        &[0.0, 0.2],
        &QuaternaryLineConfig {
            alpha: f32::NAN,
            ..QuaternaryLineConfig::default()
        },
        &theme,
    )
    .unwrap();
    ax2.validate().expect("all NaN alphas sanitized");
}
