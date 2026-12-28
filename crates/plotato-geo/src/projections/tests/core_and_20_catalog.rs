use super::*;

#[test]
fn from_name_aliases_and_case() {
    assert_eq!(
        GeoProjection::from_name("PlateCarree", None, None),
        Some(GeoProjection::PlateCarree)
    );
    assert_eq!(
        GeoProjection::from_name("equirectangular", None, None),
        Some(GeoProjection::PlateCarree)
    );
    assert_eq!(
        GeoProjection::from_name("MERCATOR", None, None),
        Some(GeoProjection::Mercator)
    );
    assert_eq!(
        GeoProjection::from_name("robinson", None, None),
        Some(GeoProjection::Robinson)
    );
    assert_eq!(
        GeoProjection::from_name("mollweide", None, None),
        Some(GeoProjection::Mollweide)
    );
    assert_eq!(
        GeoProjection::from_name("ortho", Some(-45.0), Some(30.0)),
        Some(GeoProjection::Orthographic {
            center_lon: -45.0,
            center_lat: 30.0,
        })
    );
    assert_eq!(
        GeoProjection::from_name("orthographic", None, None),
        Some(GeoProjection::Orthographic {
            center_lon: 0.0,
            center_lat: 0.0,
        })
    );
    assert_eq!(
        GeoProjection::from_name("equal_earth", None, None),
        Some(GeoProjection::EqualEarth)
    );
    assert_eq!(
        GeoProjection::from_name("EqualEarth", None, None),
        Some(GeoProjection::EqualEarth)
    );
    assert_eq!(GeoProjection::from_name("unknown", None, None), None);
}

#[test]
fn plate_carree_and_mercator_math() {
    assert_eq!(
        project_lonlat(-120.5, 42.25, GeoProjection::PlateCarree),
        Some([-120.5, 42.25])
    );
    assert_eq!(
        projection_bounds(GeoProjection::PlateCarree),
        (-180.0, 180.0, -90.0, 90.0)
    );

    let origin = project_lonlat(0.0, 0.0, GeoProjection::Mercator).unwrap();
    assert!(origin[0].abs() < 1e-12 && origin[1].abs() < 1e-12);

    let clamped_n = project_lonlat(180.0, 90.0, GeoProjection::Mercator).unwrap();
    let at_85 = project_lonlat(180.0, 85.0, GeoProjection::Mercator).unwrap();
    assert!((clamped_n[0] - PI).abs() < 1e-12);
    assert!((clamped_n[1] - at_85[1]).abs() < 1e-12);

    let (_, _, ymin, ymax) = projection_bounds(GeoProjection::Mercator);
    assert!((ymax - at_85[1]).abs() < 1e-12);
    assert!((ymin + at_85[1]).abs() < 1e-12);
}

#[test]
fn robinson_exact_table_and_smoothness() {
    for (idx, (&xf, &yf)) in ROBINSON_X.iter().zip(ROBINSON_Y.iter()).enumerate() {
        let lat = (idx as f64) * 5.0;
        let p = project_lonlat(180.0, lat, GeoProjection::Robinson).unwrap();
        assert!((p[0] - ROBINSON_FXC * PI * xf).abs() < 1e-12);
        assert!((p[1] - ROBINSON_FYC * yf).abs() < 1e-12);
    }
    // Check intermediate point stays monotonic and within bounds
    let (xmin, xmax, ymin, ymax) = projection_bounds(GeoProjection::Robinson);
    for lat_i in -90..=90 {
        let p = project_lonlat(180.0, lat_i as f64 + 0.37, GeoProjection::Robinson).unwrap();
        assert!(p[0] >= xmin && p[0] <= xmax);
        assert!(p[1] >= ymin && p[1] <= ymax);
    }
}

#[test]
fn mollweide_convergence_and_bounds() {
    let eq = project_lonlat(180.0, 0.0, GeoProjection::Mollweide).unwrap();
    assert!((eq[0] - 2.0 * SQRT_2).abs() < 1e-12);
    assert!(eq[1].abs() < 1e-12);

    let pole = project_lonlat(75.0, 90.0, GeoProjection::Mollweide).unwrap();
    assert!(pole[0].abs() < 1e-12);
    assert!((pole[1] - SQRT_2).abs() < 1e-12);

    // Verify area-preserving parametric equation residual at arbitrary latitudes
    for &lat in &[-89.9, -60.0, -23.5, 15.0, 45.0, 72.3, 89.9] {
        let p = project_lonlat(45.0, lat, GeoProjection::Mollweide).unwrap();
        let sin_theta = p[1] / SQRT_2;
        let theta = sin_theta.asin();
        let lhs = 2.0 * theta + (2.0 * theta).sin();
        let rhs = PI * lat.to_radians().sin();
        assert!((lhs - rhs).abs() < 1e-11, "lat={lat}: {lhs} != {rhs}");
    }
}

#[test]
fn equal_earth_polynomial_and_bounds() {
    let origin = project_lonlat(0.0, 0.0, GeoProjection::EqualEarth).unwrap();
    assert!(origin[0].abs() < 1e-12 && origin[1].abs() < 1e-12);

    let (xmin, xmax, ymin, ymax) = projection_bounds(GeoProjection::EqualEarth);
    let eq_east = project_lonlat(180.0, 0.0, GeoProjection::EqualEarth).unwrap();
    let pole_n = project_lonlat(0.0, 90.0, GeoProjection::EqualEarth).unwrap();
    assert!((eq_east[0] - xmax).abs() < 1e-12);
    assert!((pole_n[1] - ymax).abs() < 1e-12);
    assert!((xmin + xmax).abs() < 1e-12 && (ymin + ymax).abs() < 1e-12);
}

#[test]
fn orthographic_hemisphere_culling() {
    let proj = GeoProjection::Orthographic {
        center_lon: 0.0,
        center_lat: 20.0,
    };
    let center = project_lonlat(0.0, 20.0, proj).unwrap();
    assert!(center[0].abs() < 1e-12 && center[1].abs() < 1e-12);

    // Antimeridian / back hemisphere must be culled
    assert!(project_lonlat(180.0, -20.0, proj).is_none());
    assert!(project_lonlat(120.0, 0.0, proj).is_none());

    // Front points must lie inside unit disk
    let front = project_lonlat(30.0, 45.0, proj).unwrap();
    assert!(front[0] * front[0] + front[1] * front[1] <= 1.0 + 1e-12);
}

#[test]
fn boundary_polygons_are_closed_and_within_bounds() {
    let projs = [
        GeoProjection::PlateCarree,
        GeoProjection::Mercator,
        GeoProjection::Robinson,
        GeoProjection::Mollweide,
        GeoProjection::Orthographic {
            center_lon: 10.0,
            center_lat: 20.0,
        },
        GeoProjection::EqualEarth,
    ];
    for proj in projs {
        let b = projection_boundary(proj);
        assert!(b.len() >= 5);
        assert_eq!(b.first(), b.last());
        let (xmin, xmax, ymin, ymax) = projection_bounds(proj);
        for p in &b {
            assert!(
                p[0] >= xmin - 1e-9
                    && p[0] <= xmax + 1e-9
                    && p[1] >= ymin - 1e-9
                    && p[1] <= ymax + 1e-9
            );
        }
    }
    let ortho_b = projection_boundary(GeoProjection::Orthographic {
        center_lon: 0.0,
        center_lat: 0.0,
    });
    assert_eq!(ortho_b.len(), 129);
}

#[test]
fn polyline_antimeridian_and_back_hemisphere_splitting() {
    let crossing = [(-170.0, 10.0), (-178.0, 10.0), (178.0, 10.0), (170.0, 10.0)];
    for proj in [
        GeoProjection::PlateCarree,
        GeoProjection::Mercator,
        GeoProjection::Robinson,
        GeoProjection::Mollweide,
        GeoProjection::EqualEarth,
    ] {
        let segs = project_polyline_lonlat(&crossing, proj);
        assert_eq!(segs.len(), 2);
        let (xmin, xmax, _, _) = projection_bounds(proj);
        let max_jump = 0.45 * (xmax - xmin);
        for seg in segs {
            for w in seg.windows(2) {
                assert!((w[1][0] - w[0][0]).abs() <= max_jump);
            }
        }
    }

    // Orthographic splits across back hemisphere
    let ortho = GeoProjection::Orthographic {
        center_lon: 0.0,
        center_lat: 0.0,
    };
    let ring = [
        (-40.0, 0.0),
        (0.0, 0.0),
        (40.0, 0.0),
        (120.0, 0.0),
        (180.0, 0.0),
        (-120.0, 0.0),
        (-30.0, 10.0),
        (20.0, 10.0),
    ];
    let segs = project_polyline_lonlat(&ring, ortho);
    assert_eq!(segs.len(), 2);
    assert_eq!(segs[0].len(), 3);
    assert_eq!(segs[1].len(), 2);
}

#[test]
fn graticule_lines_generated_cleanly() {
    for proj in all_20_projections() {
        let lines = graticule_lines(proj, 30.0, 30.0);
        assert!(!lines.is_empty(), "empty graticules for {proj:?}");
        let (xmin, xmax, ymin, ymax) = projection_bounds(proj);
        for line in &lines {
            assert!(line.len() >= 2);
            for p in line {
                assert!(
                    p[0] >= xmin - 1e-9
                        && p[0] <= xmax + 1e-9
                        && p[1] >= ymin - 1e-9
                        && p[1] <= ymax + 1e-9,
                    "graticule out of bounds for {proj:?}: {p:?}"
                );
            }
        }
    }
}

#[test]
fn all_20_projections_aliases_and_canonical_round_trip() {
    for proj in all_20_projections() {
        let name = proj.canonical_name();
        let (clon, clat) = match proj {
            GeoProjection::Orthographic {
                center_lon,
                center_lat,
            } => (Some(center_lon), Some(center_lat)),
            GeoProjection::NorthPolarStereo { center_lon }
            | GeoProjection::SouthPolarStereo { center_lon }
            | GeoProjection::KavrayskiyVII { center_lon }
            | GeoProjection::WinkelTripel { center_lon }
            | GeoProjection::NorthPolarAeqd { center_lon }
            | GeoProjection::SouthPolarAeqd { center_lon }
            | GeoProjection::NorthPolarLaea { center_lon }
            | GeoProjection::SouthPolarLaea { center_lon }
            | GeoProjection::NorthPolarGnomonic { center_lon }
            | GeoProjection::SouthPolarGnomonic { center_lon } => (Some(center_lon), None),
            _ => (None, None),
        };
        assert_eq!(GeoProjection::from_name(name, clon, clat), Some(proj));
    }

    // Check new projection aliases
    for alias in ["kav7", "kavrayskiy7", "kavrayskiyvii", "kavrayskiy_vii"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(15.0), None),
            Some(GeoProjection::KavrayskiyVII { center_lon: 15.0 })
        );
    }
    for alias in ["wintri", "winkel_tripel", "winkeltripel"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(-20.0), None),
            Some(GeoProjection::WinkelTripel { center_lon: -20.0 })
        );
    }
    for alias in ["npaeqd", "north_polar_azimuthal_equidistant"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(10.0), None),
            Some(GeoProjection::NorthPolarAeqd { center_lon: 10.0 })
        );
    }
    for alias in ["spaeqd", "south_polar_azimuthal_equidistant"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(10.0), None),
            Some(GeoProjection::SouthPolarAeqd { center_lon: 10.0 })
        );
    }
    for alias in ["nplaea", "north_polar_lambert_azimuthal_equal_area"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(10.0), None),
            Some(GeoProjection::NorthPolarLaea { center_lon: 10.0 })
        );
    }
    for alias in ["splaea", "south_polar_lambert_azimuthal_equal_area"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(10.0), None),
            Some(GeoProjection::SouthPolarLaea { center_lon: 10.0 })
        );
    }
    for alias in ["npgnom", "north_polar_gnomonic"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(10.0), None),
            Some(GeoProjection::NorthPolarGnomonic { center_lon: 10.0 })
        );
    }
    for alias in ["spgnom", "south_polar_gnomonic"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(10.0), None),
            Some(GeoProjection::SouthPolarGnomonic { center_lon: 10.0 })
        );
    }
}

#[test]
fn all_20_projections_boundaries_and_bounds() {
    for proj in all_20_projections() {
        let b = projection_boundary(proj);
        assert!(b.len() >= 5, "boundary too short for {proj:?}");
        assert_eq!(b.first(), b.last(), "boundary not closed for {proj:?}");
        let (xmin, xmax, ymin, ymax) = projection_bounds(proj);
        assert!(xmin < xmax && ymin < ymax);
        for p in &b {
            assert!(p[0].is_finite() && p[1].is_finite());
            assert!(
                p[0] >= xmin - 1e-9
                    && p[0] <= xmax + 1e-9
                    && p[1] >= ymin - 1e-9
                    && p[1] <= ymax + 1e-9,
                "boundary point out of bounds for {proj:?}: {p:?}"
            );
        }
    }
}

#[test]
fn kavrayskiy7_and_winkel_tripel_math() {
    let kav = GeoProjection::KavrayskiyVII { center_lon: 0.0 };
    let origin = project_lonlat(0.0, 0.0, kav).unwrap();
    assert!(origin[0].abs() < 1e-12 && origin[1].abs() < 1e-12);
    let eq_east = project_lonlat(180.0, 0.0, kav).unwrap();
    let (_, xmax_k, _, ymax_k) = projection_bounds(kav);
    assert!((eq_east[0] - xmax_k).abs() < 1e-12);
    let pole_n = project_lonlat(0.0, 90.0, kav).unwrap();
    assert!((pole_n[1] - ymax_k).abs() < 1e-12);
    // Center longitude shift
    let shifted = GeoProjection::KavrayskiyVII { center_lon: 45.0 };
    let c = project_lonlat(45.0, 0.0, shifted).unwrap();
    assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);

    let win = GeoProjection::WinkelTripel { center_lon: 0.0 };
    let origin_w = project_lonlat(0.0, 0.0, win).unwrap();
    assert!(origin_w[0].abs() < 1e-12 && origin_w[1].abs() < 1e-12);
    let eq_w = project_lonlat(180.0, 0.0, win).unwrap();
    let (_, xmax_w, _, ymax_w) = projection_bounds(win);
    assert!((eq_w[0] - xmax_w).abs() < 1e-12);
    assert!((xmax_w - (1.0 + FRAC_PI_2)).abs() < 1e-12);
    let pole_w = project_lonlat(0.0, 90.0, win).unwrap();
    assert!((pole_w[1] - ymax_w).abs() < 1e-12);
    // Standard parallel phi1 = acos(2/pi): dx/dlon at equator == cos(phi1)? No:
    // At (dlon, 0), x = 0.5 * (dlon * (2/pi) + 2 * sin(dlon/2) / (dlon/2 / sin(dlon/2))) = 0.5 * (2*dlon/pi + dlon)
    let p_test = project_lonlat(60.0, 30.0, win).unwrap();
    let dlon = 60.0_f64.to_radians();
    let lat = 30.0_f64.to_radians();
    let alpha = (lat.cos() * (0.5 * dlon).cos()).acos();
    let sinc = alpha.sin() / alpha;
    let expected_x = 0.5 * (dlon * (2.0 / PI) + 2.0 * lat.cos() * (0.5 * dlon).sin() / sinc);
    let expected_y = 0.5 * (lat + lat.sin() / sinc);
    assert!((p_test[0] - expected_x).abs() < 1e-12);
    assert!((p_test[1] - expected_y).abs() < 1e-12);
}

#[test]
fn polar_aeqd_laea_gnomonic_math_and_clipping() {
    // AEQD
    let np_aeqd = GeoProjection::NorthPolarAeqd { center_lon: 0.0 };
    assert!(project_lonlat(0.0, -1.0, np_aeqd).is_none());
    let p0 = project_lonlat(0.0, 90.0, np_aeqd).unwrap();
    assert!(p0[0].abs() < 1e-12 && p0[1].abs() < 1e-12);
    let eq = project_lonlat(90.0, 0.0, np_aeqd).unwrap();
    assert!((eq[0] - FRAC_PI_2).abs() < 1e-12 && eq[1].abs() < 1e-12);

    let sp_aeqd = GeoProjection::SouthPolarAeqd { center_lon: 0.0 };
    assert!(project_lonlat(0.0, 1.0, sp_aeqd).is_none());
    let sp0 = project_lonlat(0.0, -90.0, sp_aeqd).unwrap();
    assert!(sp0[0].abs() < 1e-12 && sp0[1].abs() < 1e-12);
    let sp_eq = project_lonlat(0.0, 0.0, sp_aeqd).unwrap();
    assert!(sp_eq[0].abs() < 1e-12 && (sp_eq[1] - FRAC_PI_2).abs() < 1e-12);

    // LAEA
    let np_laea = GeoProjection::NorthPolarLaea { center_lon: 0.0 };
    assert!(project_lonlat(0.0, -5.0, np_laea).is_none());
    let laea_eq = project_lonlat(0.0, 0.0, np_laea).unwrap();
    assert!(laea_eq[0].abs() < 1e-12 && (laea_eq[1] + SQRT_2).abs() < 1e-12);

    let sp_laea = GeoProjection::SouthPolarLaea { center_lon: 0.0 };
    assert!(project_lonlat(0.0, 5.0, sp_laea).is_none());
    let sp_laea_eq = project_lonlat(0.0, 0.0, sp_laea).unwrap();
    assert!(sp_laea_eq[0].abs() < 1e-12 && (sp_laea_eq[1] - SQRT_2).abs() < 1e-12);

    // Gnomonic (clipped at +/- 30 deg)
    let np_gnom = GeoProjection::NorthPolarGnomonic { center_lon: 0.0 };
    assert!(project_lonlat(0.0, 29.9, np_gnom).is_none());
    assert!(project_lonlat(0.0, 0.0, np_gnom).is_none());
    let gnom_30 = project_lonlat(0.0, 30.0, np_gnom).unwrap();
    assert!(gnom_30[0].abs() < 1e-12 && (gnom_30[1] + FRAC_PI_3.tan()).abs() < 1e-12);

    let sp_gnom = GeoProjection::SouthPolarGnomonic { center_lon: 0.0 };
    assert!(project_lonlat(0.0, -29.9, sp_gnom).is_none());
    assert!(project_lonlat(0.0, 0.0, sp_gnom).is_none());
    let sp_gnom_30 = project_lonlat(0.0, -30.0, sp_gnom).unwrap();
    assert!(sp_gnom_30[0].abs() < 1e-12 && (sp_gnom_30[1] - FRAC_PI_3.tan()).abs() < 1e-12);
}
