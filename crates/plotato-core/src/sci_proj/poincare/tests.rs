use super::emit::maybe_translate;
use super::geometry::{MAX_ORIGIN_RADIUS, reflect_across_geodesic};
use super::*;
use crate::sci_proj::{NO_SPINES, test_axes};
use crate::spec::SeriesSpec;
use plotato_style::{Color, Theme};
use std::f64::consts::PI;

#[test]
fn hyperbolic_distance_symmetry_identity_and_rings() {
    let pts = [
        [0.0, 0.0],
        [0.3, 0.2],
        [-0.6, 0.5],
        [0.85, -0.4],
        [0.0, -0.95],
        [-0.12, -0.18],
    ];

    for &u in &pts {
        assert!(hyperbolic_distance(u, u).abs() < 1e-15);
        let r = u[0].hypot(u[1]);
        let expected_from_origin = 2.0 * r.atanh();
        assert!(
            (hyperbolic_distance([0.0, 0.0], u) - expected_from_origin).abs() < 1e-12,
            "origin distance mismatch for {u:?}"
        );
        for &v in &pts {
            let duv = hyperbolic_distance(u, v);
            let dvu = hyperbolic_distance(v, u);
            assert!(duv >= 0.0 && duv.is_finite());
            assert!(
                (duv - dvu).abs() < 1e-14,
                "symmetry violated: {duv} vs {dvu}"
            );
        }
    }

    // Verify r = tanh(d / 2) matches d_H(0, (r, 0)) = d
    for &d in &[0.5_f64, 1.0, 2.0, 3.5, 6.0] {
        let r = (0.5 * d).tanh();
        let got = hyperbolic_distance([0.0, 0.0], [r, 0.0]);
        assert!((got - d).abs() < 1e-12, "ring d={d}, got={got}");
    }
}

#[test]
fn hyperbolic_distance_triangle_inequality_and_edge_cases() {
    let pts = [
        [0.0, 0.0],
        [0.25, 0.4],
        [-0.5, 0.3],
        [0.7, -0.5],
        [-0.82, -0.35],
        [0.1, -0.9],
    ];

    for &u in &pts {
        for &v in &pts {
            for &w in &pts {
                let duw = hyperbolic_distance(u, w);
                let duv = hyperbolic_distance(u, v);
                let dvw = hyperbolic_distance(v, w);
                assert!(
                    duw <= duv + dvw + 1e-12,
                    "triangle inequality failed: d({u:?},{w:?})={duw} > {duv} + {dvw}"
                );
            }
        }
    }

    // Non-finite and out-of-disk handling (no panics)
    assert!(hyperbolic_distance([f64::NAN, 0.0], [0.1, 0.2]).is_nan());
    assert!(hyperbolic_distance([0.1, f64::INFINITY], [0.0, 0.0]).is_nan());
    assert!(hyperbolic_distance([1.5, 0.0], [0.0, 0.0]).is_nan());
    assert!(hyperbolic_distance([1.0, 0.0], [0.0, 0.0]).is_infinite());
}

#[test]
fn mobius_translation_is_isometric_and_invertible() {
    let origins = [[0.0, 0.0], [0.35, -0.25], [-0.6, 0.55], [0.0, 0.82]];
    let pts = [
        [0.0, 0.0],
        [0.4, 0.1],
        [-0.5, 0.4],
        [0.72, -0.48],
        [-0.2, -0.85],
    ];

    for &a in &origins {
        // Re-centering maps `origin` to (0, 0)
        let centered = mobius_translate(a, a);
        assert!(centered[0].hypot(centered[1]) < 1e-14);

        for &u in &pts {
            let tu = mobius_translate(u, a);
            assert!(tu[0].hypot(tu[1]) < 1.0, "image escaped disk: {tu:?}");

            // Exact inverse round-trip
            let roundtrip = mobius_inverse_translate(tu, a);
            assert!(
                (roundtrip[0] - u[0]).hypot(roundtrip[1] - u[1]) < 1e-12,
                "roundtrip mismatch: {roundtrip:?} vs {u:?}"
            );

            // Hyperbolic distance invariance
            for &v in &pts {
                let tv = mobius_translate(v, a);
                let d_before = hyperbolic_distance(u, v);
                let d_after = hyperbolic_distance(tu, tv);
                assert!(
                    (d_before - d_after).abs() < 1e-11,
                    "Mobius invariance violated: {d_before} vs {d_after}"
                );
            }
        }
    }

    // Non-finite inputs handled gracefully without panics
    let nan_out = mobius_translate([f64::NAN, 0.0], [0.1, 0.2]);
    assert!(nan_out[0].is_nan() && nan_out[1].is_nan());
    // Out-of-disk origin is safely clamped instead of dividing by zero
    let clamped_out = mobius_translate([0.2, 0.3], [2.0, 0.0]);
    assert!(clamped_out[0].is_finite() && clamped_out[1].is_finite());
}

#[test]
fn geodesic_orthogonality_to_unit_circle_and_diameter_case() {
    let pairs = [
        ([0.4, 0.2], [-0.3, 0.6]),
        ([0.8, 0.1], [0.2, -0.75]),
        ([-0.65, -0.55], [0.5, -0.4]),
        ([1.0, 0.0], [0.0, 1.0]), // Ideal boundary endpoints
    ];

    for &(u, v) in &pairs {
        let (c, r) = geodesic_circle(u, v).expect("non-collinear pair must yield circle");
        // Orthogonality to unit circle: |c|^2 - R^2 == 1
        let ortho_err = ((c[0] * c[0] + c[1] * c[1]) - r * r - 1.0).abs();
        assert!(
            ortho_err < 1e-11,
            "geodesic circle not orthogonal to unit disk: err={ortho_err}"
        );

        let pts = geodesic_points(u, v, 33);
        assert_eq!(pts.len(), 33);
        assert_eq!(pts[0], u);
        assert_eq!(pts[32], v);

        for &p in &pts {
            // Every sampled point lies on the orthogonal circle and inside the closed disk
            let dist_to_c = (p[0] - c[0]).hypot(p[1] - c[1]);
            assert!(
                (dist_to_c - r).abs() < 1e-11,
                "point {p:?} off geodesic circle: |p-c|={dist_to_c}, r={r}"
            );
            assert!(
                p[0].hypot(p[1]) <= 1.0 + 1e-11,
                "geodesic point {p:?} escaped unit disk"
            );
        }
    }

    // Collinear with origin -> straight diameter
    let u = [0.6, 0.3];
    let v = [-0.4, -0.2];
    assert!(geodesic_circle(u, v).is_none());
    let diam = geodesic_points(u, v, 11);
    assert_eq!(diam.len(), 11);
    for &p in &diam {
        // Cross product with u is zero
        assert!((p[0] * u[1] - p[1] * u[0]).abs() < 1e-13);
    }

    // Degenerate and invalid inputs
    assert!(geodesic_points([0.1, 0.2], [0.3, 0.4], 0).is_empty());
    assert_eq!(geodesic_points([0.1, 0.2], [0.3, 0.4], 1), vec![[0.1, 0.2]]);
    assert!(geodesic_points([f64::NAN, 0.0], [0.1, 0.2], 10).is_empty());
    assert!(geodesic_points([1.5, 0.0], [0.1, 0.2], 10).is_empty());
}

#[test]
fn geodesic_equivariance_under_mobius_translation() {
    let u = [0.55, 0.25];
    let v = [-0.35, 0.65];
    let origin = [0.3, -0.45];

    let tu = mobius_translate(u, origin);
    let tv = mobius_translate(v, origin);
    let (c_t, r_t) = geodesic_circle(tu, tv).expect("translated geodesic circle");

    let pts = geodesic_points(u, v, 25);
    for &p in &pts {
        let tp = mobius_translate(p, origin);
        let radial_err = ((tp[0] - c_t[0]).hypot(tp[1] - c_t[1]) - r_t).abs();
        assert!(
            radial_err < 1e-11,
            "Mobius image of geodesic point drifted off target geodesic: err={radial_err}"
        );
    }
}

#[test]
fn hyperbolic_tiling_edges_have_exact_constant_hyperbolic_length() {
    // {7, 3} hyperbolic tiling at depth 1:
    // central 7-gon (7 edges) + 7 neighbors meeting 3-per-vertex (7 shared spoke edges
    // between adjacent neighbors + 7 * 4 = 28 outer edges) = 42 unique undirected edges.
    let edges = hyperbolic_tiling_edges(7, 3, 1);
    assert_eq!(edges.len(), 42);

    let expected_len = 2.0 * ((PI / 7.0).cos() / (PI / 3.0).sin()).acosh();
    for (u, v) in edges {
        let d = hyperbolic_distance(u, v);
        assert!(
            (d - expected_len).abs() < 1e-10,
            "tiling edge hyperbolic length {d} != {expected_len}"
        );
    }

    // Also check {5, 4} tiling edge length invariance
    let edges_54 = hyperbolic_tiling_edges(5, 4, 1);
    assert!(!edges_54.is_empty());
    let expected_54 = 2.0 * ((PI / 5.0).cos() / (PI / 4.0).sin()).acosh();
    for (u, v) in edges_54 {
        let d = hyperbolic_distance(u, v);
        assert!(
            (d - expected_54).abs() < 1e-10,
            "{{5,4}} tiling edge hyperbolic length {d} != {expected_54}"
        );
    }

    // Euclidean {4, 4} and spherical {3, 3} return empty cleanly
    assert!(hyperbolic_tiling_edges(4, 4, 2).is_empty());
    assert!(hyperbolic_tiling_edges(3, 3, 2).is_empty());
    assert!(hyperbolic_tiling_edges(2, 5, 2).is_empty());
}

#[test]
fn horocycle_tangency_origin_passage_and_bounds() {
    let angle = 0.7_f64;
    let pts = horocycle_points(angle, 0.5, 120);
    assert_eq!(pts.len(), 121);
    // Tangent point on unit circle at i = 0
    assert!((pts[0][0] - angle.cos()).abs() < 1e-12);
    assert!((pts[0][1] - angle.sin()).abs() < 1e-12);
    // Opposite point at i = 60 passes through the disk origin for radius = 0.5
    assert!(pts[60][0].hypot(pts[60][1]) < 1e-12);
    // All points lie inside the closed unit disk
    for &p in &pts {
        assert!(p[0].hypot(p[1]) <= 1.0 + 1e-12);
    }

    // Invalid horocycle inputs return empty without panicking
    assert!(horocycle_points(0.0, 0.0, 60).is_empty());
    assert!(horocycle_points(0.0, 1.0, 60).is_empty());
    assert!(horocycle_points(f64::NAN, 0.5, 60).is_empty());
    assert!(horocycle_points(0.0, 0.5, 2).is_empty());
}

#[test]
fn recentered_nodes_and_geodesics_place_origin_at_center() {
    let mut ax = test_axes();
    let theme = Theme::ultraplot();
    let origin = [0.45, -0.3];
    let nodes = [origin, [-0.2, 0.5]];
    let labels = vec!["Center".to_string(), "Peer".to_string()];

    let gcfg = PoincareGeodesicConfig {
        origin: Some(origin),
        ..PoincareGeodesicConfig::default()
    };
    apply_poincare_geodesics(&mut ax, &[(nodes[0], nodes[1])], &gcfg, &theme);

    let ncfg = PoincareNodesConfig {
        origin: Some(origin),
        ..PoincareNodesConfig::default()
    };
    apply_poincare_nodes(&mut ax, &nodes, &labels, &ncfg, &theme);

    if let Some(SeriesSpec::Scatter { x, y, .. }) = ax.series.last() {
        assert_eq!(x.len(), 2);
        assert!(
            x[0].hypot(y[0]) < 1e-12,
            "re-centered origin must sit at (0, 0)"
        );
        let expected_peer = mobius_translate(nodes[1], origin);
        assert!((x[1] - expected_peer[0]).hypot(y[1] - expected_peer[1]) < 1e-12);
    } else {
        panic!("expected trailing Scatter series");
    }
}

#[test]
fn apply_poincare_grid_geodesics_and_nodes_emit_valid_scene() {
    let mut ax = test_axes();
    let theme = Theme::ultraplot();

    let cfg = PoincareConfig {
        distance_rings: vec![1.0, 2.0, 3.0],
        n_radial_rays: 8,
        show_ring_labels: true,
        disk_facecolor: Some(Color::from_srgb_u8(0xf8, 0xfa, 0xfc)),
        horocycles: vec![HorocycleSpec::new(0.0, 0.5)],
        tiling: Some(HyperbolicTiling {
            p: 7,
            q: 3,
            depth: 0,
            ..HyperbolicTiling::default()
        }),
        ..PoincareConfig::default()
    };
    apply_poincare_grid(&mut ax, &cfg, &theme);

    assert_eq!(ax.config.aspect, Some(1.0));
    assert_eq!(ax.config.spines, Some(NO_SPINES));
    assert_eq!(ax.config.grid_x, Some(false));
    assert_eq!(ax.config.grid_y, Some(false));
    assert_eq!(ax.patches.len(), 1);
    // 7 tiling edges + 8 radial rays + 3 distance rings + 1 horocycle + 1 boundary = 20
    assert_eq!(ax.series.len(), 20);
    // 3 ring labels
    assert_eq!(ax.annotations.len(), 3);
    assert!(ax.annotations.iter().any(|a| a.text == "d = 1"));
    assert!(ax.annotations.iter().any(|a| a.text == "d = 3"));

    // Geodesic edges (including one invalid out-of-disk edge that must be skipped)
    let edges = [
        ([0.0, 0.0], [0.5, 0.2]),
        ([0.5, 0.2], [-0.4, 0.5]),
        ([2.0, 0.0], [0.1, 0.1]),
        ([f64::NAN, 0.0], [0.1, 0.1]),
    ];
    let gcfg = PoincareGeodesicConfig {
        label: Some("Geodesics".to_string()),
        ..PoincareGeodesicConfig::default()
    };
    apply_poincare_geodesics(&mut ax, &edges, &gcfg, &theme);
    assert_eq!(ax.series.len(), 22);
    let legend_count = ax
        .series
        .iter()
        .filter(|s| matches!(s, SeriesSpec::Line { label: Some(l), .. } if l == "Geodesics"))
        .count();
    assert_eq!(legend_count, 1);

    // Nodes with conformal scaling and labels (including invalid node)
    let nodes = [[0.0, 0.0], [0.5, 0.2], [-0.4, 0.5], [f64::INFINITY, 0.0]];
    let labels = vec![
        "Root".to_string(),
        "Alpha".to_string(),
        "Beta".to_string(),
        "Invalid".to_string(),
    ];
    let ncfg = PoincareNodesConfig {
        scale_by_conformal_factor: true,
        label: Some("Nodes".to_string()),
        ..PoincareNodesConfig::default()
    };
    apply_poincare_nodes(&mut ax, &nodes, &labels, &ncfg, &theme);
    assert_eq!(ax.series.len(), 23);
    // 3 ring labels + 3 valid node labels = 6 annotations
    assert_eq!(ax.annotations.len(), 6);
    assert!(ax.annotations.iter().any(|a| a.text == "Root"));
    assert!(ax.annotations.iter().any(|a| a.text == "Alpha"));
    assert!(ax.annotations.iter().any(|a| a.text == "Beta"));
    assert!(!ax.annotations.iter().any(|a| a.text == "Invalid"));

    // Verify conformal size shrinks away from origin
    if let Some(SeriesSpec::Scatter { sizes, .. }) = ax.series.last() {
        assert_eq!(sizes.len(), 3);
        assert!(sizes[0] > sizes[1]);
        assert!(sizes[1] > sizes[2]);
    } else {
        panic!("expected trailing Scatter series for nodes");
    }
}

#[test]
fn geodesic_precision_near_boundary_and_nearly_collinear() {
    // 1. Closely spaced boundary points at theta = 0.7, dth = 1e-6: exact R = tan(dth/2).
    let th = 0.7_f64;
    let dth = 1e-6_f64;
    let u = [th.cos(), th.sin()];
    let v = [(th + dth).cos(), (th + dth).sin()];
    let (c, r) = geodesic_circle(u, v).expect("must find orthogonal circle");
    let r_exact = (0.5 * dth).tan();
    assert!(
        ((r - r_exact) / r_exact).abs() < 1e-9,
        "boundary R error too large: got {r}, exact {r_exact}"
    );
    let pts = geodesic_points(u, v, 21);
    for &p in &pts {
        let err = ((p[0] - c[0]).hypot(p[1] - c[1]) - r).abs();
        assert!(err < 1e-12, "geodesic point overshot circle: err={err}");
    }

    // 2. Very close boundary points at u = [1, 0], dth = 1e-8 must NOT return None.
    let dth8 = 1e-8_f64;
    let u8 = [1.0, 0.0];
    let v8 = [dth8.cos(), dth8.sin()];
    let (_, r8) = geodesic_circle(u8, v8).expect("dth=1e-8 must not collapse to chord");
    let r8_exact = (0.5 * dth8).tan();
    assert!(((r8 - r8_exact) / r8_exact).abs() < 1e-6);

    // reflect_across_geodesic at dth = 1e-8 reflects close to (1, 0), NOT across x-axis diameter!
    let refl = reflect_across_geodesic([0.0, 0.5], u8, v8);
    assert!(
        (refl[0] - 1.0).hypot(refl[1]) < 1e-6,
        "reflection teleported instead of inverting across tiny boundary geodesic: {refl:?}"
    );

    // 3. Interior near-boundary pair: |u| = |v| = 0.99999, dth = 1e-5.
    let rad = 0.99999_f64;
    let dth5 = 1e-5_f64;
    let ui = [rad * th.cos(), rad * th.sin()];
    let vi = [rad * (th + dth5).cos(), rad * (th + dth5).sin()];
    let (ci, ri) = geodesic_circle(ui, vi).expect("interior near-boundary circle");
    let du = (ui[0] - ci[0]).hypot(ui[1] - ci[1]);
    let dv = (vi[0] - ci[0]).hypot(vi[1] - ci[1]);
    assert!(((du - ri) / ri).abs() < 1e-10 && ((dv - ri) / ri).abs() < 1e-10);
    // Orthogonality check via 2*u.c = 1 + |u|^2.
    let ortho_rel = (2.0 * (ui[0] * ci[0] + ui[1] * ci[1]) - (1.0 + rad * rad)).abs();
    assert!(ortho_rel < 1e-12);

    // 4. Nearly collinear endpoints (huge R): smooth steps with no final jump.
    let un = [0.5, 0.0];
    let vn = [-0.5, 1e-10];
    let n_pts = 21;
    let pts_n = geodesic_points(un, vn, n_pts);
    let expected_step = 1.0 / (n_pts - 1) as f64;
    for win in pts_n.windows(2) {
        let step = (win[1][0] - win[0][0]).hypot(win[1][1] - win[0][1]);
        assert!(
            (step - expected_step).abs() < 1e-9,
            "step jump on nearly collinear geodesic: {step} vs {expected_step}"
        );
    }
}

#[test]
fn mobius_translate_large_z_and_near_boundary_origin() {
    // Large finite |z| never overflows to NaN.
    let w1 = mobius_translate([1e200, 0.0], [0.5, 0.0]);
    assert!((w1[0] + 2.0).abs() < 1e-12 && w1[1].abs() < 1e-12);
    let w2 = mobius_translate([1e308, 1e308], [0.5, 0.5]);
    assert!((w2[0] + 1.0).abs() < 1e-12 && (w2[1] + 1.0).abs() < 1e-12);

    // Boundary point near MAX_ORIGIN_RADIUS is never silently dropped by maybe_translate.
    let th = 0.7_f64;
    let z = [th.cos(), th.sin()];
    let orig = [MAX_ORIGIN_RADIUS * th.cos(), MAX_ORIGIN_RADIUS * th.sin()];
    let mapped = maybe_translate(z, Some(orig)).expect("valid boundary point must not drop");
    assert!(mapped[0].hypot(mapped[1]) <= 1.0 + 1e-15);
}

#[test]
fn horocycle_mobius_recentering_preserves_uniform_sampling() {
    let mut ax = test_axes();
    let theme = Theme::ultraplot();
    let cfg = PoincareConfig {
        distance_rings: Vec::new(),
        n_radial_rays: 0,
        horocycles: vec![HorocycleSpec::new(0.0, 0.5)],
        origin: Some([0.95, 0.0]),
        n_circle_pts: 180,
        ..PoincareConfig::default()
    };
    apply_poincare_grid(&mut ax, &cfg, &theme);

    // First series (zorder 5) is the transformed horocycle.
    let horo = ax
        .series
        .iter()
        .find(|s| matches!(s, SeriesSpec::Line { zorder: 5, .. }))
        .expect("expected horocycle series");
    if let SeriesSpec::Line { x, y, .. } = horo {
        assert_eq!(x.len(), 181);
        // Image horocycle has radius 0.975 centered at (0.025, 0.0).
        let expected_r = 0.975_f64;
        let expected_chord = 2.0 * expected_r * (PI / 180.0).sin();
        let mut max_chord = 0.0_f64;
        for i in 0..x.len() - 1 {
            let d = (x[i + 1] - x[i]).hypot(y[i + 1] - y[i]);
            max_chord = max_chord.max(d);
            let rad_err = ((x[i] - 0.025).hypot(y[i]) - expected_r).abs();
            assert!(rad_err < 1e-10, "horocycle point off circle: err={rad_err}");
        }
        assert!(
            (max_chord - expected_chord).abs() < 1e-6,
            "non-uniform horocycle sampling: max_chord={max_chord}, expected={expected_chord}"
        );
    }
}
