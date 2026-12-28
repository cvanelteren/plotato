use super::projection::project_lower_hemisphere_unit;
use super::*;
use crate::sci_proj::{NO_SPINES, test_axes};
use crate::spec::{PatchSpec, SeriesSpec};
use plotato_style::{Color, Theme};

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[test]
fn wulff_and_schmidt_closed_form_formulas() {
    // Cardinal horizontal points (plunge = 0 deg) lie on the unit primitive circle.
    for kind in [StereonetKind::Wulff, StereonetKind::Schmidt] {
        let n = project_plunge_trend(0.0, 0.0, kind);
        let e = project_plunge_trend(90.0, 0.0, kind);
        let s = project_plunge_trend(180.0, 0.0, kind);
        let w = project_plunge_trend(270.0, 0.0, kind);
        let center = project_plunge_trend(123.0, 90.0, kind);

        assert!((n[0]).abs() < 1e-12 && (n[1] - 1.0).abs() < 1e-12);
        assert!((e[0] - 1.0).abs() < 1e-12 && (e[1]).abs() < 1e-12);
        assert!((s[0]).abs() < 1e-12 && (s[1] + 1.0).abs() < 1e-12);
        assert!((w[0] + 1.0).abs() < 1e-12 && (w[1]).abs() < 1e-12);
        assert!(center[0].abs() < 1e-12 && center[1].abs() < 1e-12);
    }

    // Exact analytical radii across arbitrary plunges and trends.
    for &plunge in &[0.0_f64, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0] {
        for &trend in &[0.0_f64, 37.0, 135.0, 225.0, 315.0] {
            let colat = (90.0_f64 - plunge).to_radians();
            let r_wulff_expected = (0.5 * colat).tan();
            let r_schmidt_expected = 2.0_f64.sqrt() * (0.5 * colat).sin();

            let pw = project_plunge_trend(trend, plunge, StereonetKind::Wulff);
            let ps = project_plunge_trend(trend, plunge, StereonetKind::Schmidt);

            let rw = (pw[0] * pw[0] + pw[1] * pw[1]).sqrt();
            let rs = (ps[0] * ps[0] + ps[1] * ps[1]).sqrt();

            assert!(
                (rw - r_wulff_expected).abs() < 1e-12,
                "Wulff mismatch at trend={trend}, plunge={plunge}: got {rw}, expected {r_wulff_expected}"
            );
            assert!(
                (rs - r_schmidt_expected).abs() < 1e-12,
                "Schmidt mismatch at trend={trend}, plunge={plunge}: got {rs}, expected {r_schmidt_expected}"
            );
            // Schmidt equal-area maps every intermediate plunge strictly outside Wulff.
            if plunge > 0.0 && plunge < 90.0 {
                assert!(rs > rw);
            }
        }
    }

    // Upper-hemisphere negative plunge wraps antipodally into the lower hemisphere.
    let p_neg = project_plunge_trend(40.0, -30.0, StereonetKind::Wulff);
    let p_pos = project_plunge_trend(220.0, 30.0, StereonetKind::Wulff);
    assert!((p_neg[0] - p_pos[0]).abs() < 1e-12);
    assert!((p_neg[1] - p_pos[1]).abs() < 1e-12);
}

#[test]
fn unit_circle_containment_for_all_projections() {
    for kind in [StereonetKind::Wulff, StereonetKind::Schmidt] {
        for strike in (0..360).step_by(30) {
            for dip in [0.0, 15.0, 45.0, 75.0, 90.0] {
                let trace = project_strike_dip_plane(strike as f64, dip, kind, 91);
                assert_eq!(trace.len(), 91);
                for &[x, y] in &trace {
                    let r2 = x * x + y * y;
                    assert!(
                        r2 <= 1.0 + 1e-11,
                        "plane point outside unit circle: ({x}, {y}), r2={r2}"
                    );
                }
                // Endpoints lie on the primitive circle.
                let first = trace[0];
                let last = trace[trace.len() - 1];
                assert!(((first[0] * first[0] + first[1] * first[1]) - 1.0).abs() < 1e-11);
                assert!(((last[0] * last[0] + last[1] * last[1]) - 1.0).abs() < 1e-11);
                if dip == 0.0 {
                    // Horizontal plane sweeps the full closed 360-degree primitive circle.
                    assert!((first[0] - last[0]).abs() < 1e-11);
                    assert!((first[1] - last[1]).abs() < 1e-11);
                } else {
                    // Inclined/vertical plane sweeps the 180-degree lower-hemisphere arc.
                    assert!((first[0] + last[0]).abs() < 1e-11);
                    assert!((first[1] + last[1]).abs() < 1e-11);
                }
            }
        }

        // Small circles across full-interior, equator-crossing, and 90-deg great-circle cases.
        for &(tr, pl, ha) in &[
            (0.0, 0.0, 30.0),
            (45.0, 20.0, 35.0),
            (120.0, 65.0, 25.0),
            (210.0, 90.0, 40.0),
            (300.0, 10.0, 90.0),
        ] {
            let segs = small_circle(tr, pl, ha, kind, 72);
            assert!(!segs.is_empty());
            for seg in &segs {
                for &[x, y] in seg {
                    assert!(x * x + y * y <= 1.0 + 1e-11);
                }
            }
        }
    }
}

#[test]
fn pole_orthogonality_and_right_hand_rule() {
    // Plane striking North (0 deg), dipping 30 deg East -> pole plunges 60 deg West (270 deg).
    let (tr, pl) = pole_to_plane(0.0, 30.0);
    assert!((tr - 270.0).abs() < 1e-12);
    assert!((pl - 60.0).abs() < 1e-12);

    // Plane striking East (90 deg), dipping 45 deg South -> pole plunges 45 deg North (0 deg).
    let (tr2, pl2) = pole_to_plane(90.0, 45.0);
    assert!(tr2.abs() < 1e-12);
    assert!((pl2 - 45.0).abs() < 1e-12);

    // Verify exact 3D orthogonality between pole vector and every vector on the plane.
    for strike in (0..360).step_by(25) {
        for &dip in &[0.0_f64, 12.0, 35.0, 60.0, 89.0, 90.0] {
            let s_rad = (strike as f64).to_radians();
            let d_rad = dip.to_radians();
            let strike_vec = [s_rad.sin(), s_rad.cos(), 0.0];
            let dip_vec = [
                d_rad.cos() * s_rad.cos(),
                -d_rad.cos() * s_rad.sin(),
                d_rad.sin(),
            ];

            let (ptr, ppl) = pole_to_plane(strike as f64, dip);
            let pole_vec = plunge_trend_to_unit_vec(ptr, ppl);

            assert!(
                dot(pole_vec, strike_vec).abs() < 1e-12,
                "pole not orthogonal to strike for ({strike}, {dip})"
            );
            assert!(
                dot(pole_vec, dip_vec).abs() < 1e-12,
                "pole not orthogonal to dip for ({strike}, {dip})"
            );
            assert!(pole_vec[2] >= -1e-12, "pole must lie in lower hemisphere");
        }
    }
}

#[test]
fn small_circle_splitting_and_wulff_circularity() {
    // Fully interior small circle: 1 closed curve.
    let interior = small_circle(60.0, 60.0, 20.0, StereonetKind::Wulff, 73);
    assert_eq!(interior.len(), 1);
    let first = interior[0][0];
    let last = interior[0][interior[0].len() - 1];
    assert!((first[0] - last[0]).abs() < 1e-11 && (first[1] - last[1]).abs() < 1e-11);

    // In Wulff projection, a small circle projects to an exact Euclidean circle.
    // Fit the circumcenter from 3 well-spaced points and verify all points share the same radius.
    let pts = &interior[0];
    let p0 = pts[0];
    let p1 = pts[pts.len() / 3];
    let p2 = pts[(2 * pts.len()) / 3];
    let d = 2.0 * (p0[0] * (p1[1] - p2[1]) + p1[0] * (p2[1] - p0[1]) + p2[0] * (p0[1] - p1[1]));
    assert!(d.abs() > 1e-9);
    let a0 = p0[0] * p0[0] + p0[1] * p0[1];
    let a1 = p1[0] * p1[0] + p1[1] * p1[1];
    let a2 = p2[0] * p2[0] + p2[1] * p2[1];
    let cx = (a0 * (p1[1] - p2[1]) + a1 * (p2[1] - p0[1]) + a2 * (p0[1] - p1[1])) / d;
    let cy = (a0 * (p2[0] - p1[0]) + a1 * (p0[0] - p2[0]) + a2 * (p1[0] - p0[0])) / d;
    let r_ref = ((p0[0] - cx).powi(2) + (p0[1] - cy).powi(2)).sqrt();
    for &[x, y] in pts {
        let r = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
        assert!((r - r_ref).abs() < 1e-10, "Wulff small circle not circular");
    }

    // Equator-crossing small circle splits cleanly into 2 arcs meeting the unit circle.
    let split = small_circle(45.0, 15.0, 35.0, StereonetKind::Schmidt, 90);
    assert_eq!(split.len(), 2);
    for arc in &split {
        assert!(arc.len() >= 2);
        let a = arc[0];
        let b = arc[arc.len() - 1];
        assert!(((a[0] * a[0] + a[1] * a[1]) - 1.0).abs() < 1e-10);
        assert!(((b[0] * b[0] + b[1] * b[1]) - 1.0).abs() < 1e-10);
    }

    // 90-deg half-angle produces 1 great circle (not duplicated).
    let gc = small_circle(30.0, 40.0, 90.0, StereonetKind::Schmidt, 65);
    assert_eq!(gc.len(), 1);
}

#[test]
fn ipf_fundamental_triangle_containment_and_symmetry() {
    // Exact Wulff vertices: [001]=(0,0), [101]=(sqrt(2)-1, 0), [111]=((sqrt(3)-1)/2, (sqrt(3)-1)/2).
    let v001 = project_ipf_direction([0.0, 0.0, 1.0], StereonetKind::Wulff);
    let v101 = project_ipf_direction([1.0, 0.0, 1.0], StereonetKind::Wulff);
    let v111 = project_ipf_direction([1.0, 1.0, 1.0], StereonetKind::Wulff);

    assert!(v001[0].abs() < 1e-12 && v001[1].abs() < 1e-12);
    assert!((v101[0] - (2.0_f64.sqrt() - 1.0)).abs() < 1e-12 && v101[1].abs() < 1e-12);
    let c111 = 0.5 * (3.0_f64.sqrt() - 1.0);
    assert!((v111[0] - c111).abs() < 1e-12 && (v111[1] - c111).abs() < 1e-12);

    // Cubic symmetry equivalence: all permutations and sign flips of [1, -2, 3] map identically.
    let base = project_ipf_direction([1.0, -2.0, 3.0], StereonetKind::Wulff);
    for dir in [
        [3.0, 1.0, 2.0],
        [-2.0, 3.0, -1.0],
        [-3.0, -2.0, 1.0],
        [2.0, -1.0, -3.0],
    ] {
        let p = project_ipf_direction(dir, StereonetKind::Wulff);
        assert!((p[0] - base[0]).abs() < 1e-12 && (p[1] - base[1]).abs() < 1e-12);
    }

    // Every direction lies inside the Wulff fundamental triangle:
    // 0 <= y <= x and (x + 1)^2 + y^2 <= 2.
    for dir in [
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 2.0],
        [1.0, 2.0, 3.0],
        [-5.0, 7.0, 2.0],
        [0.3, -0.8, 0.5],
    ] {
        let [x, y] = project_ipf_direction(dir, StereonetKind::Wulff);
        assert!(y >= -1e-12 && y <= x + 1e-12);
        assert!((x + 1.0).powi(2) + y * y <= 2.0 + 1e-11);
    }

    // Standard EBSD RGB corners.
    let c001 = ipf_cubic_color([0.0, 0.0, 1.0]);
    let c101 = ipf_cubic_color([1.0, 0.0, 1.0]);
    let c111 = ipf_cubic_color([1.0, 1.0, 1.0]);
    assert!((c001.r - 1.0).abs() < 1e-6 && c001.g < 1e-6 && c001.b < 1e-6);
    assert!(c101.r < 1e-6 && (c101.g - 1.0).abs() < 1e-6 && c101.b < 1e-6);
    assert!(c111.r < 1e-6 && c111.g < 1e-6 && (c111.b - 1.0).abs() < 1e-6);
}

#[test]
fn axes_spec_emission_grid_planes_poles_and_ipf() {
    let theme = Theme::ultraplot();

    // 1. Stereonet grid + planes + poles emission.
    let mut ax = test_axes();
    let grid_cfg = StereonetConfig {
        kind: StereonetKind::Schmidt,
        grid_spacing_deg: 15.0,
        facecolor: Some(Color::from_srgb_u8(0xf8, 0xf9, 0xfa)),
        ..StereonetConfig::default()
    };
    apply_stereonet_grid(&mut ax, &grid_cfg, &theme);

    assert_eq!(ax.config.aspect, Some(1.0));
    assert_eq!(ax.config.spines, Some(NO_SPINES));
    assert_eq!(ax.config.grid_x, Some(false));
    assert_eq!(ax.config.grid_y, Some(false));
    assert_eq!(ax.patches.len(), 1); // background disk
    assert!(ax.series.len() > 10); // meridians + parallels + primitive + ticks
    let cardinal_texts: Vec<&str> = ax.annotations.iter().map(|a| a.text.as_str()).collect();
    assert!(cardinal_texts.contains(&"N"));
    assert!(cardinal_texts.contains(&"E"));
    assert!(cardinal_texts.contains(&"S"));
    assert!(cardinal_texts.contains(&"W"));

    let before_planes = ax.series.len();
    let planes_cfg = StereonetPlanesConfig {
        kind: StereonetKind::Schmidt,
        label: Some("Foliation".to_string()),
        show_poles: true,
        ..StereonetPlanesConfig::default()
    };
    apply_stereonet_planes(
        &mut ax,
        &[35.0, 120.0, f64::NAN],
        &[40.0, 65.0, 20.0],
        &planes_cfg,
        &theme,
    );
    // 2 valid planes (lines) + 1 pole scatter series.
    assert_eq!(ax.series.len(), before_planes + 3);

    let before_poles = ax.series.len();
    let poles_cfg = StereonetPolesConfig {
        kind: StereonetKind::Schmidt,
        label: Some("Lineations".to_string()),
        point_labels: Some(vec!["L1".to_string(), "L2".to_string()]),
        ..StereonetPolesConfig::default()
    };
    apply_stereonet_poles(&mut ax, &[45.0, 210.0], &[30.0, 55.0], &poles_cfg, &theme);
    assert_eq!(ax.series.len(), before_poles + 1);
    assert!(ax.annotations.iter().any(|a| a.text == "L1"));
    assert!(ax.annotations.iter().any(|a| a.text == "L2"));

    // 2. IPF triangle emission.
    let mut ipf_ax = test_axes();
    let ipf_cfg = IpfTriangleConfig {
        facecolor: Some(Color::from_srgb_u8(0xfd, 0xfd, 0xfd)),
        direction_labels: Some(vec!["[112]".to_string(), "[123]".to_string()]),
        ..IpfTriangleConfig::default()
    };
    apply_ipf_triangle(
        &mut ipf_ax,
        &[[1.0, 1.0, 2.0], [1.0, 2.0, 3.0], [0.0, 0.0, 0.0]],
        &ipf_cfg,
        &theme,
    );
    assert_eq!(ipf_ax.config.aspect, Some(1.0));
    assert_eq!(ipf_ax.config.spines, Some(NO_SPINES));
    assert_eq!(ipf_ax.patches.len(), 1);
    let scatter_count = ipf_ax
        .series
        .iter()
        .filter(|s| matches!(s, SeriesSpec::Scatter { .. }))
        .count();
    assert_eq!(scatter_count, 2); // zero vector skipped; 2 valid colored markers emitted
    let ipf_texts: Vec<&str> = ipf_ax.annotations.iter().map(|a| a.text.as_str()).collect();
    assert!(ipf_texts.contains(&"[001]"));
    assert!(ipf_texts.contains(&"[101]"));
    assert!(ipf_texts.contains(&"[111]"));
    assert!(ipf_texts.contains(&"[112]"));
    assert!(ipf_texts.contains(&"[123]"));
}

#[test]
fn non_finite_and_empty_inputs_never_panic() {
    assert!(project_plunge_trend(f64::NAN, 30.0, StereonetKind::Wulff)[0].is_nan());
    assert!(project_plunge_trend(10.0, f64::INFINITY, StereonetKind::Schmidt)[1].is_nan());
    assert!(project_strike_dip_plane(f64::NAN, 45.0, StereonetKind::Wulff, 50).is_empty());
    assert!(project_strike_dip_plane(30.0, 45.0, StereonetKind::Wulff, 0).is_empty());
    assert!(pole_to_plane(f64::NEG_INFINITY, 30.0).0.is_nan());
    assert!(small_circle(0.0, 30.0, f64::NAN, StereonetKind::Wulff, 50).is_empty());
    assert!(small_circle(0.0, 30.0, 20.0, StereonetKind::Wulff, 0).is_empty());
    assert!(project_ipf_direction([0.0, 0.0, 0.0], StereonetKind::Wulff)[0].is_nan());
    assert!(project_ipf_direction([f64::NAN, 1.0, 1.0], StereonetKind::Schmidt)[0].is_nan());

    let theme = Theme::ultraplot();
    let mut ax = test_axes();
    apply_stereonet_planes(&mut ax, &[], &[], &StereonetPlanesConfig::default(), &theme);
    apply_stereonet_poles(&mut ax, &[], &[], &StereonetPolesConfig::default(), &theme);
    apply_stereonet_plane_poles(&mut ax, &[], &[], &StereonetPolesConfig::default(), &theme);
    apply_ipf_triangle(&mut ax, &[], &IpfTriangleConfig::default(), &theme);
    assert!(
        ax.series
            .iter()
            .all(|s| !matches!(s, SeriesSpec::Scatter { .. }))
    );
}

#[test]
fn schmidt_equal_area_and_additional_emitters() {
    // Equal-area check: a polar cap of colatitude psi around vertical down has
    // solid angle 2*pi*(1 - cos(psi)) = (1 - cos(psi)) of hemisphere area.
    // Under Schmidt projection, projected radius r satisfies r^2 = 1 - cos(psi) = 1 - sin(plunge).
    for &plunge in &[10.0_f64, 30.0, 45.0, 70.0] {
        let p = project_plunge_trend(25.0, plunge, StereonetKind::Schmidt);
        let r2 = p[0] * p[0] + p[1] * p[1];
        let expected_area_frac = 1.0 - plunge.to_radians().sin();
        assert!((r2 - expected_area_frac).abs() < 1e-12);
    }

    // StereonetKind parsing.
    assert_eq!(
        StereonetKind::from_name("Wulff").ok(),
        Some(StereonetKind::Wulff)
    );
    assert_eq!(
        StereonetKind::from_name("equal-area").ok(),
        Some(StereonetKind::Schmidt)
    );
    assert!(StereonetKind::from_name("mercator").is_err());

    // Azimuth ticks + blank grid + small circle + plane poles + Schmidt IPF uniform color.
    let theme = Theme::ultraplot();
    let mut ax = test_axes();
    let cfg = StereonetConfig {
        kind: StereonetKind::Wulff,
        show_grid: false,
        show_cardinals: true,
        show_azimuth_ticks: true,
        azimuth_tick_spacing_deg: 30.0,
        ..StereonetConfig::default()
    };
    apply_stereonet_grid(&mut ax, &cfg, &theme);
    assert!(ax.annotations.iter().any(|a| a.text == "30\u{00b0}"));

    let before = ax.series.len();
    apply_stereonet_small_circle(
        &mut ax,
        45.0,
        20.0,
        35.0,
        &StereonetPlanesConfig {
            kind: StereonetKind::Wulff,
            label: Some("Cone".to_string()),
            ..StereonetPlanesConfig::default()
        },
        &theme,
    );
    assert_eq!(ax.series.len(), before + 2); // split into 2 arcs across primitive circle

    let before_pp = ax.series.len();
    apply_stereonet_plane_poles(
        &mut ax,
        &[0.0, 90.0],
        &[30.0, 60.0],
        &StereonetPolesConfig {
            kind: StereonetKind::Wulff,
            ..StereonetPolesConfig::default()
        },
        &theme,
    );
    assert_eq!(ax.series.len(), before_pp + 1);

    let mut ipf_schmidt = test_axes();
    apply_ipf_triangle(
        &mut ipf_schmidt,
        &[[1.0, 0.0, 2.0], [1.0, 2.0, 2.0]],
        &IpfTriangleConfig {
            kind: StereonetKind::Schmidt,
            color_by_ipf: false,
            ..IpfTriangleConfig::default()
        },
        &theme,
    );
    let scatters = ipf_schmidt
        .series
        .iter()
        .filter(|s| matches!(s, SeriesSpec::Scatter { .. }))
        .count();
    assert_eq!(scatters, 1); // batched uniform scatter
}

#[test]
fn horizontal_plane_sweeps_full_primitive_circle() {
    for kind in [StereonetKind::Wulff, StereonetKind::Schmidt] {
        for dip in [0.0_f64, 180.0, -180.0] {
            let trace = project_strike_dip_plane(37.0, dip, kind, 91);
            assert_eq!(trace.len(), 91);
            let first = trace[0];
            let last = trace[trace.len() - 1];
            assert!((first[0] - last[0]).abs() < 1e-11);
            assert!((first[1] - last[1]).abs() < 1e-11);
            let min_x = trace.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
            let max_x = trace.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
            let min_y = trace.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
            let max_y = trace.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
            assert!(min_x < -0.95 && max_x > 0.95 && min_y < -0.95 && max_y > 0.95);
        }
    }
}

#[test]
fn extreme_magnitude_vectors_avoid_overflow_and_underflow() {
    let ref_101 = reduce_cubic_direction([1.0, 0.0, 1.0]).unwrap();
    let big_101 = reduce_cubic_direction([1e200, 0.0, 1e200]).unwrap();
    for k in 0..3 {
        assert!((big_101[k] - ref_101[k]).abs() < 1e-12);
    }
    let proj_big = project_ipf_direction([1e200, 0.0, 1e200], StereonetKind::Wulff);
    let proj_ref = project_ipf_direction([1.0, 0.0, 1.0], StereonetKind::Wulff);
    assert!((proj_big[0] - proj_ref[0]).abs() < 1e-12);
    assert!((proj_big[1] - proj_ref[1]).abs() < 1e-12);

    let c_big = ipf_cubic_color([1e200, 0.0, 1e200]);
    assert!(c_big.r < 1e-6 && (c_big.g - 1.0).abs() < 1e-6 && c_big.b < 1e-6);

    let tiny_111 = reduce_cubic_direction([1e-200, 1e-200, 1e-200]).unwrap();
    let ref_111 = reduce_cubic_direction([1.0, 1.0, 1.0]).unwrap();
    for k in 0..3 {
        assert!((tiny_111[k] - ref_111[k]).abs() < 1e-12);
    }

    let lh_big = project_lower_hemisphere_unit([1e200, 0.0, 1e200], StereonetKind::Wulff);
    let lh_tiny = project_lower_hemisphere_unit([1e-200, 0.0, 1e-200], StereonetKind::Wulff);
    let lh_ref = project_lower_hemisphere_unit([1.0, 0.0, 1.0], StereonetKind::Wulff);
    assert!((lh_big[0] - lh_ref[0]).abs() < 1e-12 && (lh_big[1] - lh_ref[1]).abs() < 1e-12);
    assert!((lh_tiny[0] - lh_ref[0]).abs() < 1e-12 && (lh_tiny[1] - lh_ref[1]).abs() < 1e-12);
}

#[test]
fn plane_pole_color_matching_and_cycle_advancement() {
    let theme = Theme::ultraplot();
    let mut ax = test_axes();
    apply_stereonet_grid(&mut ax, &StereonetConfig::default(), &theme);
    let grid_len = ax.series.len();

    let cfg = StereonetPlanesConfig {
        cycle_colors: true,
        show_poles: true,
        ..StereonetPlanesConfig::default()
    };
    apply_stereonet_planes(
        &mut ax,
        &[10.0, 70.0, 140.0],
        &[30.0, 50.0, 70.0],
        &cfg,
        &theme,
    );

    let line_colors: Vec<Color> = ax.series[grid_len..]
        .iter()
        .filter_map(|s| match s {
            SeriesSpec::Line { color, .. } => Some(*color),
            _ => None,
        })
        .collect();
    let pole_colors: Vec<Color> = ax.series[grid_len..]
        .iter()
        .filter_map(|s| match s {
            SeriesSpec::Scatter { color, .. } => Some(*color),
            _ => None,
        })
        .collect();
    assert_eq!(line_colors.len(), 3);
    assert_eq!(pole_colors, line_colors);
    assert_eq!(line_colors[0], theme.cycle.color_at(0));
    assert_eq!(line_colors[1], theme.cycle.color_at(1));
    assert_eq!(line_colors[2], theme.cycle.color_at(2));

    // Subsequent poles and small circle calls advance the cycle instead of repeating 0/1/2.
    let before_p1 = ax.series.len();
    apply_stereonet_poles(
        &mut ax,
        &[30.0],
        &[45.0],
        &StereonetPolesConfig::default(),
        &theme,
    );
    let before_p2 = ax.series.len();
    apply_stereonet_poles(
        &mut ax,
        &[60.0],
        &[45.0],
        &StereonetPolesConfig::default(),
        &theme,
    );
    let before_sc = ax.series.len();
    apply_stereonet_small_circle(
        &mut ax,
        90.0,
        60.0,
        15.0,
        &StereonetPlanesConfig::default(),
        &theme,
    );

    let col_p1 = match &ax.series[before_p1] {
        SeriesSpec::Scatter { color, .. } => *color,
        _ => panic!("expected Scatter"),
    };
    let col_p2 = match &ax.series[before_p2] {
        SeriesSpec::Scatter { color, .. } => *color,
        _ => panic!("expected Scatter"),
    };
    let col_sc = match &ax.series[before_sc] {
        SeriesSpec::Line { color, .. } => *color,
        _ => panic!("expected Line"),
    };
    assert_eq!(col_p1, theme.cycle.color_at(3));
    assert_eq!(col_p2, theme.cycle.color_at(4));
    assert_eq!(col_sc, theme.cycle.color_at(5));
}

#[test]
fn nan_fontsize_alpha_and_fractional_azimuth_labels() {
    let theme = Theme::ultraplot();
    let mut ax = test_axes();
    let cfg = StereonetConfig {
        cardinal_fontsize: f64::NAN,
        facecolor: Some(Color {
            r: 0.95,
            g: 0.95,
            b: 0.95,
            a: f32::NAN,
        }),
        show_azimuth_ticks: true,
        azimuth_tick_spacing_deg: 7.5,
        ..StereonetConfig::default()
    };
    apply_stereonet_grid(&mut ax, &cfg, &theme);

    for ann in &ax.annotations {
        if let Some(fs) = ann.font_size {
            assert!(
                fs.is_finite() && fs > 0.0,
                "non-finite font_size on {:?}",
                ann.text
            );
        }
    }
    for patch in &ax.patches {
        if let PatchSpec::Circle { alpha, .. } = patch {
            assert!(alpha.is_finite());
        }
    }
    assert!(ax.annotations.iter().any(|a| a.text == "7.5\u{00b0}"));
    assert!(ax.annotations.iter().any(|a| a.text == "22.5\u{00b0}"));

    let mut ipf_ax = test_axes();
    apply_ipf_triangle(
        &mut ipf_ax,
        &[],
        &IpfTriangleConfig {
            facecolor: Some(Color {
                r: 1.0,
                g: 1.0,
                b: 1.0,
                a: f32::NAN,
            }),
            ..IpfTriangleConfig::default()
        },
        &theme,
    );
    for patch in &ipf_ax.patches {
        if let PatchSpec::Polygon { alpha, .. } = patch {
            assert!(alpha.is_finite());
        }
    }
}

#[test]
fn small_circle_n_pts_one_and_near_vertical_precision() {
    // n_pts == 1 with half_angle_deg > 0 returns a point ON the small circle, not the axis.
    let axis_pt = project_plunge_trend(30.0, 45.0, StereonetKind::Wulff);
    let segs = small_circle(30.0, 45.0, 25.0, StereonetKind::Wulff, 1);
    assert_eq!(segs.len(), 1);
    assert_eq!(segs[0].len(), 1);
    let p = segs[0][0];
    let dist_from_axis = (p[0] - axis_pt[0]).hypot(p[1] - axis_pt[1]);
    assert!(
        dist_from_axis > 0.1,
        "n_pts=1 returned cone axis instead of circle point"
    );

    // Recover 3D unit vector via inverse Wulff stereographic projection and verify angle == 25 deg.
    let r2 = p[0] * p[0] + p[1] * p[1];
    let u3 = [
        2.0 * p[0] / (1.0 + r2),
        2.0 * p[1] / (1.0 + r2),
        (1.0 - r2) / (1.0 + r2),
    ];
    let c3 = plunge_trend_to_unit_vec(30.0, 45.0);
    let angle_deg = dot(u3, c3).clamp(-1.0, 1.0).acos().to_degrees();
    assert!(
        (angle_deg - 25.0).abs() < 1e-10,
        "expected 25 deg, got {angle_deg}"
    );

    // Near-vertical axis maintains precision in cos_phi.
    let near_vert = small_circle(30.0, 89.99999, 20.0, StereonetKind::Wulff, 65);
    assert_eq!(near_vert.len(), 1);
    let c_nv = plunge_trend_to_unit_vec(30.0, 89.99999);
    for &[x, y] in &near_vert[0] {
        let rr = x * x + y * y;
        let v3 = [
            2.0 * x / (1.0 + rr),
            2.0 * y / (1.0 + rr),
            (1.0 - rr) / (1.0 + rr),
        ];
        let ang = dot(v3, c_nv).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(
            (ang - 20.0).abs() < 1e-9,
            "near-vertical small circle angle drift: {ang}"
        );
    }
}
