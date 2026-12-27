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

fn all_20_projections() -> [GeoProjection; 20] {
    [
        GeoProjection::PlateCarree,
        GeoProjection::Mercator,
        GeoProjection::Robinson,
        GeoProjection::Mollweide,
        GeoProjection::Orthographic {
            center_lon: -30.0,
            center_lat: 25.0,
        },
        GeoProjection::EqualEarth,
        GeoProjection::Hammer,
        GeoProjection::Aitoff,
        GeoProjection::Sinusoidal,
        GeoProjection::EckertIV,
        GeoProjection::NorthPolarStereo { center_lon: 0.0 },
        GeoProjection::SouthPolarStereo { center_lon: 0.0 },
        GeoProjection::KavrayskiyVII { center_lon: 0.0 },
        GeoProjection::WinkelTripel { center_lon: 0.0 },
        GeoProjection::NorthPolarAeqd { center_lon: 0.0 },
        GeoProjection::SouthPolarAeqd { center_lon: 0.0 },
        GeoProjection::NorthPolarLaea { center_lon: 0.0 },
        GeoProjection::SouthPolarLaea { center_lon: 0.0 },
        GeoProjection::NorthPolarGnomonic { center_lon: 0.0 },
        GeoProjection::SouthPolarGnomonic { center_lon: 0.0 },
    ]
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

fn all_30_projections() -> [GeoProjection; 30] {
    [
        GeoProjection::PlateCarree,
        GeoProjection::Mercator,
        GeoProjection::Robinson,
        GeoProjection::Mollweide,
        GeoProjection::Orthographic {
            center_lon: -30.0,
            center_lat: 25.0,
        },
        GeoProjection::EqualEarth,
        GeoProjection::Hammer,
        GeoProjection::Aitoff,
        GeoProjection::Sinusoidal,
        GeoProjection::EckertIV,
        GeoProjection::NorthPolarStereo { center_lon: 0.0 },
        GeoProjection::SouthPolarStereo { center_lon: 0.0 },
        GeoProjection::KavrayskiyVII { center_lon: 0.0 },
        GeoProjection::WinkelTripel { center_lon: 0.0 },
        GeoProjection::NorthPolarAeqd { center_lon: 0.0 },
        GeoProjection::SouthPolarAeqd { center_lon: 0.0 },
        GeoProjection::NorthPolarLaea { center_lon: 0.0 },
        GeoProjection::SouthPolarLaea { center_lon: 0.0 },
        GeoProjection::NorthPolarGnomonic { center_lon: 0.0 },
        GeoProjection::SouthPolarGnomonic { center_lon: 0.0 },
        GeoProjection::LambertConformal {
            center_lon: -96.0,
            center_lat: 39.0,
            std_parallels: (33.0, 45.0),
        },
        GeoProjection::AlbersEqualArea {
            center_lon: -96.0,
            center_lat: 39.0,
            std_parallels: (33.0, 45.0),
        },
        GeoProjection::LambertAzimuthalEqualArea {
            center_lon: 10.0,
            center_lat: 52.0,
        },
        GeoProjection::AzimuthalEquidistant {
            center_lon: 0.0,
            center_lat: 40.0,
        },
        GeoProjection::Stereographic {
            center_lon: -10.0,
            center_lat: 50.0,
        },
        GeoProjection::Gnomonic {
            center_lon: 0.0,
            center_lat: 30.0,
        },
        GeoProjection::TransverseMercator {
            center_lon: 15.0,
            center_lat: 0.0,
        },
        GeoProjection::Miller { center_lon: 0.0 },
        GeoProjection::EquidistantConic {
            center_lon: -96.0,
            center_lat: 39.0,
            std_parallels: (33.0, 45.0),
        },
        GeoProjection::Geostationary {
            center_lon: -75.0,
            satellite_height: 35_785_831.0,
        },
    ]
}

#[test]
fn all_30_projections_builtin_names_aliases_and_round_trip() {
    assert_eq!(GeoProjection::builtin_names().len(), 51);
    for &name in GeoProjection::builtin_names() {
        let proj = GeoProjection::from_name(name, None, None)
            .unwrap_or_else(|| panic!("builtin name {name} failed to parse"));
        assert_eq!(proj.canonical_name(), name);
    }

    // Verify all 10 new short Cartopy/PROJ aliases
    assert!(matches!(
        GeoProjection::from_name("lcc", Some(-96.0), None),
        Some(GeoProjection::LambertConformal {
            center_lon: -96.0,
            center_lat: 39.0,
            std_parallels: (33.0, 45.0)
        })
    ));
    assert!(matches!(
        GeoProjection::from_name("aea", Some(-96.0), None),
        Some(GeoProjection::AlbersEqualArea {
            center_lon: -96.0,
            center_lat: 39.0,
            std_parallels: (33.0, 45.0)
        })
    ));
    assert_eq!(
        GeoProjection::from_name("laea", Some(10.0), Some(50.0)),
        Some(GeoProjection::LambertAzimuthalEqualArea {
            center_lon: 10.0,
            center_lat: 50.0,
        })
    );
    assert_eq!(
        GeoProjection::from_name("aeqd", Some(-20.0), Some(30.0)),
        Some(GeoProjection::AzimuthalEquidistant {
            center_lon: -20.0,
            center_lat: 30.0,
        })
    );
    assert_eq!(
        GeoProjection::from_name("stere", Some(0.0), Some(45.0)),
        Some(GeoProjection::Stereographic {
            center_lon: 0.0,
            center_lat: 45.0,
        })
    );
    assert_eq!(
        GeoProjection::from_name("gnom", Some(5.0), Some(40.0)),
        Some(GeoProjection::Gnomonic {
            center_lon: 5.0,
            center_lat: 40.0,
        })
    );
    assert_eq!(
        GeoProjection::from_name("tmerc", Some(9.0), Some(0.0)),
        Some(GeoProjection::TransverseMercator {
            center_lon: 9.0,
            center_lat: 0.0,
        })
    );
    assert_eq!(
        GeoProjection::from_name("mill", Some(180.0), None),
        Some(GeoProjection::Miller { center_lon: 180.0 })
    );
    assert!(matches!(
        GeoProjection::from_name("eqdc", Some(-96.0), None),
        Some(GeoProjection::EquidistantConic {
            center_lon: -96.0,
            center_lat: 39.0,
            std_parallels: (33.0, 45.0)
        })
    ));
    assert!(matches!(
        GeoProjection::from_name("geos", Some(-75.0), None),
        Some(GeoProjection::Geostationary {
            center_lon: -75.0,
            satellite_height
        }) if (satellite_height - 35_785_831.0).abs() < 1e-6
    ));
}

#[test]
fn all_30_projections_boundaries_bounds_and_graticules() {
    for proj in all_30_projections() {
        let b = projection_boundary(proj);
        assert!(b.len() >= 5, "boundary too short for {proj:?}");
        assert_eq!(b.first(), b.last(), "boundary not closed for {proj:?}");
        let (xmin, xmax, ymin, ymax) = projection_bounds(proj);
        assert!(xmin < xmax && ymin < ymax, "invalid bounds for {proj:?}");
        for p in &b {
            assert!(p[0].is_finite() && p[1].is_finite());
            assert!(
                p[0] >= xmin - 1e-6
                    && p[0] <= xmax + 1e-6
                    && p[1] >= ymin - 1e-6
                    && p[1] <= ymax + 1e-6,
                "boundary point out of bounds for {proj:?}: {p:?} vs ({xmin}, {xmax}, {ymin}, {ymax})"
            );
        }

        let lines = graticule_lines(proj, 30.0, 30.0);
        assert!(!lines.is_empty(), "empty graticules for {proj:?}");
        for line in &lines {
            assert!(line.len() >= 2);
            for p in line {
                assert!(
                    p[0] >= xmin - 1e-6
                        && p[0] <= xmax + 1e-6
                        && p[1] >= ymin - 1e-6
                        && p[1] <= ymax + 1e-6,
                    "graticule out of bounds for {proj:?}: {p:?} vs ({xmin}, {xmax}, {ymin}, {ymax})"
                );
            }
        }
    }
}

#[test]
fn new_10_projections_exact_math() {
    // 1. LambertConformal: center projects to (0, 0), north pole projects to x=0
    let lcc = GeoProjection::LambertConformal {
        center_lon: -96.0,
        center_lat: 39.0,
        std_parallels: (33.0, 45.0),
    };
    let c = project_lonlat(-96.0, 39.0, lcc).unwrap();
    assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
    let east = project_lonlat(-75.0, 35.0, lcc).unwrap();
    let west = project_lonlat(-117.0, 35.0, lcc).unwrap();
    assert!((east[0] + west[0]).abs() < 1e-12);
    assert!((east[1] - west[1]).abs() < 1e-12);
    assert!(east[0] > 0.0);
    // Far south clipped
    assert!(project_lonlat(-96.0, -80.0, lcc).is_none());

    // 2. AlbersEqualArea: center projects to (0, 0), symmetric E/W
    let aea = GeoProjection::AlbersEqualArea {
        center_lon: -96.0,
        center_lat: 39.0,
        std_parallels: (33.0, 45.0),
    };
    let c = project_lonlat(-96.0, 39.0, aea).unwrap();
    assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
    let p_e = project_lonlat(-80.0, 40.0, aea).unwrap();
    let p_w = project_lonlat(-112.0, 40.0, aea).unwrap();
    assert!((p_e[0] + p_w[0]).abs() < 1e-12 && (p_e[1] - p_w[1]).abs() < 1e-12);

    // 3. LambertAzimuthalEqualArea: center -> (0,0), antipode -> None, 90 deg away -> r = sqrt(2)
    let laea = GeoProjection::LambertAzimuthalEqualArea {
        center_lon: 0.0,
        center_lat: 0.0,
    };
    let c = project_lonlat(0.0, 0.0, laea).unwrap();
    assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
    assert!(project_lonlat(180.0, 0.0, laea).is_none());
    let q = project_lonlat(90.0, 0.0, laea).unwrap();
    assert!((q[0] - SQRT_2).abs() < 1e-12 && q[1].abs() < 1e-12);

    // 4. AzimuthalEquidistant: distance from center equals angular distance in radians
    let aeqd = GeoProjection::AzimuthalEquidistant {
        center_lon: 0.0,
        center_lat: 0.0,
    };
    let c = project_lonlat(0.0, 0.0, aeqd).unwrap();
    assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
    let q = project_lonlat(90.0, 0.0, aeqd).unwrap();
    assert!((q[0] - FRAC_PI_2).abs() < 1e-12 && q[1].abs() < 1e-12);
    assert!(project_lonlat(180.0, 0.0, aeqd).is_none());

    // 5. Stereographic: center -> (0,0), 90 deg away -> r = 2.0, back hemisphere -> None
    let stere = GeoProjection::Stereographic {
        center_lon: 0.0,
        center_lat: 0.0,
    };
    let c = project_lonlat(0.0, 0.0, stere).unwrap();
    assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
    let q = project_lonlat(90.0, 0.0, stere).unwrap();
    assert!((q[0] - 2.0).abs() < 1e-12 && q[1].abs() < 1e-12);
    assert!(project_lonlat(120.0, 0.0, stere).is_none());

    // 6. Gnomonic: center -> (0,0), 45 deg -> tan(45) = 1.0, >60 deg -> None
    let gnom = GeoProjection::Gnomonic {
        center_lon: 0.0,
        center_lat: 0.0,
    };
    let c = project_lonlat(0.0, 0.0, gnom).unwrap();
    assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
    let q = project_lonlat(45.0, 0.0, gnom).unwrap();
    assert!((q[0] - 1.0).abs() < 1e-12 && q[1].abs() < 1e-12);
    assert!(project_lonlat(65.0, 0.0, gnom).is_none());

    // 7. TransverseMercator: center -> (0,0), central meridian y = lat - lat0
    let tmerc = GeoProjection::TransverseMercator {
        center_lon: 15.0,
        center_lat: 10.0,
    };
    let c = project_lonlat(15.0, 10.0, tmerc).unwrap();
    assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
    let north = project_lonlat(15.0, 55.0, tmerc).unwrap();
    assert!(north[0].abs() < 1e-12 && (north[1] - 45.0_f64.to_radians()).abs() < 1e-12);
    assert!(project_lonlat(120.0, 0.0, tmerc).is_none());

    // 8. Miller: center -> (0,0), poles finite at 1.25 * ln(tan(81 deg))
    let mill = GeoProjection::Miller { center_lon: 30.0 };
    let c = project_lonlat(30.0, 0.0, mill).unwrap();
    assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
    let pole = project_lonlat(30.0, 90.0, mill).unwrap();
    let expected_ymax = 1.25 * (FRAC_PI_4 + 0.4 * FRAC_PI_2).tan().ln();
    assert!((pole[1] - expected_ymax).abs() < 1e-12);

    // 9. EquidistantConic: center -> (0,0), central meridian spacing equals delta-lat in radians
    let eqdc = GeoProjection::EquidistantConic {
        center_lon: -96.0,
        center_lat: 39.0,
        std_parallels: (33.0, 45.0),
    };
    let c = project_lonlat(-96.0, 39.0, eqdc).unwrap();
    assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
    let p_n = project_lonlat(-96.0, 49.0, eqdc).unwrap();
    assert!(p_n[0].abs() < 1e-12 && (p_n[1] - 10.0_f64.to_radians()).abs() < 1e-12);

    // 10. Geostationary: sub-satellite -> (0,0), back hemisphere -> None, horizon radius exact
    let geos = GeoProjection::Geostationary {
        center_lon: -75.0,
        satellite_height: 35_785_831.0,
    };
    let c = project_lonlat(-75.0, 0.0, geos).unwrap();
    assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
    assert!(project_lonlat(105.0, 0.0, geos).is_none());
    let (_, rmax, _, _) = projection_bounds(geos);
    let front = project_lonlat(-45.0, 30.0, geos).unwrap();
    assert!(front[0] * front[0] + front[1] * front[1] < rmax * rmax);
}

#[test]
fn center_lon_shifting_for_global_projections() {
    for proj in [
        GeoProjection::PlateCarree,
        GeoProjection::Mercator,
        GeoProjection::Robinson,
        GeoProjection::Mollweide,
        GeoProjection::EqualEarth,
        GeoProjection::Hammer,
        GeoProjection::Aitoff,
        GeoProjection::Sinusoidal,
        GeoProjection::EckertIV,
    ] {
        // Point at center_lon should map to x == 0
        let p = project_lonlat_shifted(180.0, 0.0, proj, 180.0).unwrap();
        assert!(
            p[0].abs() < 1e-12 && p[1].abs() < 1e-12,
            "failed for {proj:?}"
        );
        // Shifted with center_lon = 0 matches unshifted project_lonlat
        let a = project_lonlat_shifted(-45.0, 30.0, proj, 0.0).unwrap();
        let b = project_lonlat(-45.0, 30.0, proj).unwrap();
        assert!((a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12);
    }

    // Polyline crossing the prime meridian splits when centered at 180° (seam is at 0°)
    let crossing_zero = [(-10.0, 0.0), (-2.0, 0.0), (2.0, 0.0), (10.0, 0.0)];
    let segs = project_polyline_lonlat_shifted(&crossing_zero, GeoProjection::Robinson, 180.0);
    assert_eq!(segs.len(), 2);

    // Projections with their own center_lon ignore the external center_lon argument
    let ortho = GeoProjection::Orthographic {
        center_lon: -30.0,
        center_lat: 0.0,
    };
    assert_eq!(
        project_lonlat_shifted(-30.0, 0.0, ortho, 90.0),
        project_lonlat(-30.0, 0.0, ortho)
    );
}

#[test]
fn regional_extent_bounds_and_polar_boundinglat() {
    // Regional PlateCarree
    let (xmin, xmax, ymin, ymax) = projection_extent_bounds(
        GeoProjection::PlateCarree,
        0.0,
        Some((-130.0, -65.0)),
        Some((24.0, 50.0)),
        None,
    );
    assert!((xmin - (-130.0)).abs() < 1e-9);
    assert!((xmax - (-65.0)).abs() < 1e-9);
    assert!((ymin - 24.0).abs() < 1e-9);
    assert!((ymax - 50.0).abs() < 1e-9);

    // Polar boundinglat exact radius
    let np = GeoProjection::NorthPolarStereo { center_lon: 0.0 };
    let (xmin, xmax, ymin, ymax) = projection_extent_bounds(np, 0.0, None, None, Some(60.0));
    let expected_r = (0.5 * 30.0_f64.to_radians()).tan();
    assert!((xmax - expected_r).abs() < 1e-12);
    assert!((xmin + expected_r).abs() < 1e-12);
    assert!((ymax - expected_r).abs() < 1e-12);
    assert!((ymin + expected_r).abs() < 1e-12);

    // Polar boundary: round == true -> circle (129 pts), round == false -> square (5 pts)
    let b_round = projection_extent_boundary(np, 0.0, None, None, Some(60.0), true);
    assert_eq!(b_round.len(), 129);
    assert_eq!(b_round.first(), b_round.last());
    let b_square = projection_extent_boundary(np, 0.0, None, None, Some(60.0), false);
    assert_eq!(b_square.len(), 5);
    assert_eq!(b_square.first(), b_square.last());

    // Regional LCC curved boundary vs rectangular boundary
    let lcc = GeoProjection::LambertConformal {
        center_lon: -96.0,
        center_lat: 39.0,
        std_parallels: (33.0, 45.0),
    };
    let b_curved = projection_extent_boundary(
        lcc,
        0.0,
        Some((-125.0, -67.0)),
        Some((24.0, 50.0)),
        None,
        true,
    );
    assert!(b_curved.len() > 10);
    assert_eq!(b_curved.first(), b_curved.last());
    let b_rect = projection_extent_boundary(
        lcc,
        0.0,
        Some((-125.0, -67.0)),
        Some((24.0, 50.0)),
        None,
        false,
    );
    assert_eq!(b_rect.len(), 5);
}

#[test]
fn geo_tick_label_formatting_and_generation() {
    assert_eq!(format_geo_tick_label(-60.0, true, false), "60°W");
    assert_eq!(format_geo_tick_label(0.0, true, false), "0°");
    assert_eq!(format_geo_tick_label(30.0, true, false), "30°E");
    assert_eq!(format_geo_tick_label(180.0, true, false), "180°");
    assert_eq!(format_geo_tick_label(30.0, false, false), "30°N");
    assert_eq!(format_geo_tick_label(-60.0, false, false), "60°S");
    assert_eq!(format_geo_tick_label(0.0, false, false), "0°");
    assert_eq!(format_geo_tick_label(45.5, false, true), "45°30'N");
    assert_eq!(format_geo_tick_label(-122.25, true, true), "122°15'W");

    // PlateCarree regional ticks
    let ticks = geo_tick_labels(
        GeoProjection::PlateCarree,
        0.0,
        30.0,
        15.0,
        Some((-120.0, -60.0)),
        Some((15.0, 45.0)),
        None,
        false,
    );
    assert!(
        ticks
            .iter()
            .any(|t| t.is_lon && t.side == 0 && t.label == "90°W")
    );
    assert!(
        ticks
            .iter()
            .any(|t| t.is_lon && t.side == 1 && t.label == "60°W")
    );
    assert!(
        ticks
            .iter()
            .any(|t| !t.is_lon && t.side == 2 && t.label == "30°N")
    );
    assert!(
        ticks
            .iter()
            .any(|t| !t.is_lon && t.side == 3 && t.label == "45°N")
    );

    // Polar ticks with boundinglat
    let polar_ticks = geo_tick_labels(
        GeoProjection::NorthPolarStereo { center_lon: 0.0 },
        0.0,
        60.0,
        30.0,
        None,
        None,
        Some(60.0),
        false,
    );
    assert_eq!(polar_ticks.len(), 6);
    assert!(polar_ticks.iter().any(|t| t.label == "0°"));
    assert!(polar_ticks.iter().any(|t| t.label == "60°E"));
    assert!(polar_ticks.iter().any(|t| t.label == "60°W"));
    assert!(polar_ticks.iter().any(|t| t.label == "180°"));
}

fn all_42_projections() -> Vec<GeoProjection> {
    let mut v = all_30_projections().to_vec();
    v.extend([
        GeoProjection::RotatedPole {
            pole_lon: -170.0,
            pole_lat: 40.0,
            central_rotated_lon: 0.0,
        },
        GeoProjection::InterruptedGoodeHomolosine { center_lon: 0.0 },
        GeoProjection::UTM {
            zone: 18,
            southern: false,
        },
        GeoProjection::NearsidePerspective {
            center_lon: -75.0,
            center_lat: 35.0,
            satellite_height: 35_785_831.0,
        },
        GeoProjection::EckertI { center_lon: 0.0 },
        GeoProjection::EckertII { center_lon: 0.0 },
        GeoProjection::EckertIII { center_lon: 0.0 },
        GeoProjection::EckertV { center_lon: 0.0 },
        GeoProjection::EckertVI { center_lon: 0.0 },
        GeoProjection::Cassini {
            center_lon: 10.0,
            center_lat: 20.0,
        },
        GeoProjection::Polyconic {
            center_lon: -96.0,
            center_lat: 39.0,
        },
        GeoProjection::CylindricalEqualArea {
            center_lon: 0.0,
            std_parallel: 30.0,
        },
    ]);
    v
}

#[test]
fn new_12_projections_from_name_aliases() {
    for alias in ["rotpole", "rotatedpole", "rotated_pole", "rotated-pole"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(-162.0), Some(39.25)),
            Some(GeoProjection::RotatedPole {
                pole_lon: -162.0,
                pole_lat: 39.25,
                central_rotated_lon: 0.0,
            })
        );
    }
    assert_eq!(
        GeoProjection::from_name("rotpole", None, None),
        Some(GeoProjection::RotatedPole {
            pole_lon: 0.0,
            pole_lat: 90.0,
            central_rotated_lon: 0.0,
        })
    );

    for alias in [
        "igh",
        "goode",
        "goodehomolosine",
        "interruptedgoodehomolosine",
        "interrupted_goode_homolosine",
    ] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(15.0), None),
            Some(GeoProjection::InterruptedGoodeHomolosine { center_lon: 15.0 })
        );
    }

    assert_eq!(
        GeoProjection::from_name("utm", None, None),
        Some(GeoProjection::UTM {
            zone: 31,
            southern: false,
        })
    );
    assert_eq!(
        GeoProjection::from_name("utm", Some(-122.0), Some(-30.0)),
        Some(GeoProjection::UTM {
            zone: 10,
            southern: true,
        })
    );

    for alias in ["nsper", "nearsideperspective", "nearside_perspective"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(-75.0), Some(40.0)),
            Some(GeoProjection::NearsidePerspective {
                center_lon: -75.0,
                center_lat: 40.0,
                satellite_height: 35_785_831.0,
            })
        );
    }

    for alias in ["eck1", "eckert1", "eckert_i"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(10.0), None),
            Some(GeoProjection::EckertI { center_lon: 10.0 })
        );
    }
    for alias in ["eck2", "eckert2", "eckert_ii"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(10.0), None),
            Some(GeoProjection::EckertII { center_lon: 10.0 })
        );
    }
    for alias in ["eck3", "eckert3", "eckert_iii"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(10.0), None),
            Some(GeoProjection::EckertIII { center_lon: 10.0 })
        );
    }
    for alias in ["eck5", "eckert5", "eckert_v"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(10.0), None),
            Some(GeoProjection::EckertV { center_lon: 10.0 })
        );
    }
    for alias in ["eck6", "eckert6", "eckert_vi"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(10.0), None),
            Some(GeoProjection::EckertVI { center_lon: 10.0 })
        );
    }
    for alias in ["cass", "cassini"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(-2.0), Some(53.0)),
            Some(GeoProjection::Cassini {
                center_lon: -2.0,
                center_lat: 53.0,
            })
        );
    }
    for alias in ["poly", "polyconic"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(-96.0), Some(39.0)),
            Some(GeoProjection::Polyconic {
                center_lon: -96.0,
                center_lat: 39.0,
            })
        );
    }
    for alias in ["cea", "lambertcylindrical", "cylindrical_equal_area"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(5.0), None),
            Some(GeoProjection::CylindricalEqualArea {
                center_lon: 5.0,
                std_parallel: 0.0,
            })
        );
    }
    assert_eq!(
        GeoProjection::from_name("behrmann", Some(5.0), None),
        Some(GeoProjection::CylindricalEqualArea {
            center_lon: 5.0,
            std_parallel: 30.0,
        })
    );
    for alias in ["gall", "peters", "gall_peters"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(5.0), None),
            Some(GeoProjection::CylindricalEqualArea {
                center_lon: 5.0,
                std_parallel: 45.0,
            })
        );
    }
}

#[test]
fn all_42_projections_boundaries_bounds_graticules_and_metadata() {
    let projs = all_42_projections();
    assert_eq!(projs.len(), 42);
    for proj in projs {
        assert_eq!(proj.bounds(), projection_bounds(proj));
        let b = projection_boundary(proj);
        assert!(b.len() >= 5, "boundary too short for {proj:?}");
        assert_eq!(b.first(), b.last(), "boundary not closed for {proj:?}");
        let (xmin, xmax, ymin, ymax) = proj.bounds();
        assert!(xmin < xmax && ymin < ymax, "invalid bounds for {proj:?}");
        for p in &b {
            assert!(p[0].is_finite() && p[1].is_finite());
            assert!(
                p[0] >= xmin - 1e-6
                    && p[0] <= xmax + 1e-6
                    && p[1] >= ymin - 1e-6
                    && p[1] <= ymax + 1e-6,
                "boundary point out of bounds for {proj:?}: {p:?} vs ({xmin}, {xmax}, {ymin}, {ymax})"
            );
        }

        let lines = graticule_lines(proj, 30.0, 30.0);
        assert!(!lines.is_empty(), "empty graticules for {proj:?}");
        for line in &lines {
            assert!(line.len() >= 2);
            for p in line {
                assert!(
                    p[0] >= xmin - 1e-6
                        && p[0] <= xmax + 1e-6
                        && p[1] >= ymin - 1e-6
                        && p[1] <= ymax + 1e-6,
                    "graticule out of bounds for {proj:?}: {p:?} vs ({xmin}, {xmax}, {ymin}, {ymax})"
                );
            }
        }
    }

    // Verify is_global() and center_lon()
    assert!(GeoProjection::InterruptedGoodeHomolosine { center_lon: 10.0 }.is_global());
    assert!(GeoProjection::EckertVI { center_lon: 20.0 }.is_global());
    assert!(
        GeoProjection::CylindricalEqualArea {
            center_lon: 0.0,
            std_parallel: 30.0,
        }
        .is_global()
    );
    assert!(
        !GeoProjection::NearsidePerspective {
            center_lon: 0.0,
            center_lat: 0.0,
            satellite_height: 35_785_831.0,
        }
        .is_global()
    );
    assert!(
        !GeoProjection::UTM {
            zone: 18,
            southern: false,
        }
        .is_global()
    );
    assert!(
        (GeoProjection::UTM {
            zone: 18,
            southern: false,
        }
        .center_lon()
            - (-75.0))
            .abs()
            < 1e-12
    );
}

#[test]
fn all_42_projections_forward_inverse_round_trip() {
    for proj in all_42_projections() {
        // Choose test points guaranteed to be visible for each projection
        let test_points: Vec<(f64, f64)> = match proj {
            GeoProjection::NorthPolarStereo { center_lon }
            | GeoProjection::NorthPolarAeqd { center_lon }
            | GeoProjection::NorthPolarLaea { center_lon }
            | GeoProjection::NorthPolarGnomonic { center_lon } => {
                vec![
                    (center_lon, 60.0),
                    (center_lon + 45.0, 75.0),
                    (center_lon - 90.0, 50.0),
                ]
            }
            GeoProjection::SouthPolarStereo { center_lon }
            | GeoProjection::SouthPolarAeqd { center_lon }
            | GeoProjection::SouthPolarLaea { center_lon }
            | GeoProjection::SouthPolarGnomonic { center_lon } => {
                vec![
                    (center_lon, -60.0),
                    (center_lon + 45.0, -75.0),
                    (center_lon - 90.0, -50.0),
                ]
            }
            GeoProjection::Orthographic {
                center_lon,
                center_lat,
            }
            | GeoProjection::Gnomonic {
                center_lon,
                center_lat,
            }
            | GeoProjection::Stereographic {
                center_lon,
                center_lat,
            }
            | GeoProjection::NearsidePerspective {
                center_lon,
                center_lat,
                ..
            } => vec![
                (center_lon, center_lat),
                (
                    normalize_lon_keep_180(center_lon + 15.0),
                    (center_lat + 10.0).clamp(-80.0, 80.0),
                ),
                (
                    normalize_lon_keep_180(center_lon - 20.0),
                    (center_lat - 12.0).clamp(-80.0, 80.0),
                ),
            ],
            GeoProjection::Geostationary { center_lon, .. } => vec![
                (center_lon, 0.0),
                (normalize_lon_keep_180(center_lon + 25.0), 20.0),
                (normalize_lon_keep_180(center_lon - 30.0), -25.0),
            ],
            GeoProjection::UTM { zone, .. } => {
                let lon0 = utm_central_meridian(zone);
                vec![(lon0, 0.0), (lon0 + 2.5, 40.5), (lon0 - 2.0, -33.2)]
            }
            GeoProjection::TransverseMercator {
                center_lon,
                center_lat,
            } => vec![
                (center_lon, center_lat),
                (normalize_lon_keep_180(center_lon + 20.0), 35.0),
                (normalize_lon_keep_180(center_lon - 15.0), -25.0),
            ],
            _ => vec![
                (-120.0, 35.0),
                (-60.0, -20.0),
                (0.0, 0.0),
                (25.0, 52.0),
                (135.0, -30.0),
                (100.0, 65.0),
            ],
        };

        for (lon, lat) in test_points {
            let [x, y] = proj
                .project(lon, lat)
                .unwrap_or_else(|| panic!("project failed for {proj:?} at ({lon}, {lat})"));
            let (rlon, rlat) = proj.inverse(x, y).unwrap_or_else(|| {
                panic!("inverse failed for {proj:?} at ({x}, {y}) from ({lon}, {lat})")
            });
            let dlon = normalize_lon_keep_180(rlon - lon).abs();
            let dlat = (rlat - lat).abs();
            assert!(
                dlon < 1e-4 && dlat < 1e-4,
                "round-trip mismatch for {proj:?}: ({lon}, {lat}) -> ({x}, {y}) -> ({rlon}, {rlat})"
            );
        }
    }
}

#[test]
fn new_12_projections_exact_math_and_clipping() {
    // 1. RotatedPole: pole maps to +90°, identity when pole_lat=90, out-of-bounds inverse -> None
    let rp = GeoProjection::RotatedPole {
        pole_lon: -170.0,
        pole_lat: 40.0,
        central_rotated_lon: 0.0,
    };
    let pole_pt = rp.project(-170.0, 40.0).unwrap();
    assert!((pole_pt[1] - 90.0).abs() < 1e-9);
    assert!(rp.inverse(200.0, 0.0).is_none());
    let rp_id = GeoProjection::RotatedPole {
        pole_lon: 0.0,
        pole_lat: 90.0,
        central_rotated_lon: 0.0,
    };
    assert_eq!(rp_id.project(-45.0, 30.0), Some([-45.0, 30.0]));

    // 2. InterruptedGoodeHomolosine: smooth transition at 40.7367°, 6 lobes, gore gap -> None
    let igh = GeoProjection::InterruptedGoodeHomolosine { center_lon: 0.0 };
    let below = igh.project(-100.0, 40.73).unwrap();
    let above = igh.project(-100.0, 40.74).unwrap();
    assert!((below[0] - above[0]).abs() < 1e-9);
    assert!((above[1] - below[1]).abs() < 1e-3);
    // Point inside northern ocean gore between N1 (-100°) and N2 (+30°) at x = -40°_rad, lat = 70°
    let gore_x = (-40.0_f64).to_radians();
    let gore_y = 1.25;
    assert!(
        igh.inverse(gore_x, gore_y).is_none(),
        "expected None inside IGH gore"
    );

    // 3. UTM: central meridian, 0.9996 scale, southern false northing, >90° clipping
    let utm_n = GeoProjection::UTM {
        zone: 18,
        southern: false,
    };
    let utm_s = GeoProjection::UTM {
        zone: 18,
        southern: true,
    };
    let p_n = utm_n.project(-75.0, 45.0).unwrap();
    assert!(p_n[0].abs() < 1e-12);
    assert!((p_n[1] - UTM_K0 * FRAC_PI_4).abs() < 1e-12);
    let p_s = utm_s.project(-75.0, 0.0).unwrap();
    assert!((p_s[1] - UTM_K0 * FRAC_PI_2).abs() < 1e-12);
    assert!(utm_n.project(105.0, 0.0).is_none());

    // 4. NearsidePerspective: matches Geostationary at center_lat=0, clips behind horizon
    let nsper = GeoProjection::NearsidePerspective {
        center_lon: -75.0,
        center_lat: 0.0,
        satellite_height: 35_785_831.0,
    };
    let geos = GeoProjection::Geostationary {
        center_lon: -75.0,
        satellite_height: 35_785_831.0,
    };
    let a = nsper.project(-50.0, 25.0).unwrap();
    let b = geos.project(-50.0, 25.0).unwrap();
    assert!((a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12);
    assert!(nsper.project(105.0, 0.0).is_none());
    assert!(nsper.inverse(2.0, 0.0).is_none());

    // 5. Eckert I, II, III, V, VI: origin (0,0), 2:1 aspect ratio, out-of-domain inverse -> None
    for proj in [
        GeoProjection::EckertI { center_lon: 0.0 },
        GeoProjection::EckertII { center_lon: 0.0 },
        GeoProjection::EckertIII { center_lon: 0.0 },
        GeoProjection::EckertV { center_lon: 0.0 },
        GeoProjection::EckertVI { center_lon: 0.0 },
    ] {
        let o = proj.project(0.0, 0.0).unwrap();
        assert!(o[0].abs() < 1e-12 && o[1].abs() < 1e-12);
        let (xmin, xmax, ymin, ymax) = proj.bounds();
        assert!(((xmax - xmin) / (ymax - ymin) - 2.0).abs() < 1e-12);
        assert!(proj.inverse(xmax + 0.1, 0.0).is_none());
        assert!(proj.inverse(0.0, ymax + 0.1).is_none());
    }

    // 6. Cassini: central meridian y = lat - lat0, equator x = dlon
    let cass = GeoProjection::Cassini {
        center_lon: 10.0,
        center_lat: 20.0,
    };
    let c = cass.project(10.0, 20.0).unwrap();
    assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
    let n = cass.project(10.0, 50.0).unwrap();
    assert!(n[0].abs() < 1e-12 && (n[1] - 30.0_f64.to_radians()).abs() < 1e-12);

    // 7. Polyconic: equator x = dlon, central meridian y = lat - lat0
    let poly = GeoProjection::Polyconic {
        center_lon: -96.0,
        center_lat: 39.0,
    };
    let c = poly.project(-96.0, 39.0).unwrap();
    assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
    let eq = poly.project(-66.0, 0.0).unwrap();
    assert!((eq[0] - 30.0_f64.to_radians()).abs() < 1e-12);
    assert!((eq[1] + 39.0_f64.to_radians()).abs() < 1e-12);

    // 8. CylindricalEqualArea: Behrmann (30°), Gall-Peters (45°), Lambert (0°)
    let behr = GeoProjection::CylindricalEqualArea {
        center_lon: 0.0,
        std_parallel: 30.0,
    };
    let k0 = 30.0_f64.to_radians().cos();
    let p = behr.project(60.0, 30.0).unwrap();
    assert!((p[0] - 60.0_f64.to_radians() * k0).abs() < 1e-12);
    assert!((p[1] - 0.5 / k0).abs() < 1e-12);
}

#[test]
fn goode_homolosine_splits_ocean_gore_lobe_transitions_without_streaking() {
    let igh = GeoProjection::InterruptedGoodeHomolosine { center_lon: 0.0 };

    // Northern parallel at 45°N crosses 1 gore at -40° -> 2 clean segments
    let north_par: Vec<(f64, f64)> = (-180..=180).step_by(3).map(|l| (l as f64, 45.0)).collect();
    let north_segs = project_polyline_lonlat(&north_par, igh);
    assert_eq!(north_segs.len(), 2, "expected 2 northern lobe segments");

    // Southern parallel at 45°S crosses 3 gores at -100°, -20°, +80° -> 4 clean segments
    let south_par: Vec<(f64, f64)> = (-180..=180).step_by(3).map(|l| (l as f64, -45.0)).collect();
    let south_segs = project_polyline_lonlat(&south_par, igh);
    assert_eq!(south_segs.len(), 4, "expected 4 southern lobe segments");

    // Equator is continuous across all lobes -> 1 segment
    let eq: Vec<(f64, f64)> = (-180..=180).step_by(3).map(|l| (l as f64, 0.0)).collect();
    let eq_segs = project_polyline_lonlat(&eq, igh);
    assert_eq!(eq_segs.len(), 1, "equator should remain continuous");

    // Meridian crossing the equator at lon=100° remains 1 continuous segment
    let mer: Vec<(f64, f64)> = (-84..=84).step_by(3).map(|b| (100.0, b as f64)).collect();
    let mer_segs = project_polyline_lonlat(&mer, igh);
    assert_eq!(mer_segs.len(), 1, "meridian should cross equator cleanly");
}

fn all_51_projections() -> Vec<GeoProjection> {
    let mut v = all_42_projections();
    v.extend([
        GeoProjection::Healpix { center_lon: 0.0 },
        GeoProjection::Spilhaus,
        GeoProjection::ObliqueMercator {
            center_lon: 10.0,
            center_lat: 45.0,
            azimuth_deg: 45.0,
        },
        GeoProjection::NaturalEarth { center_lon: 0.0 },
        GeoProjection::NaturalEarthII { center_lon: 0.0 },
        GeoProjection::WagnerIV { center_lon: 0.0 },
        GeoProjection::WagnerVII { center_lon: 0.0 },
        GeoProjection::Bonne {
            center_lon: 0.0,
            std_parallel: 40.0,
        },
        GeoProjection::TwoPointEquidistant {
            lon1: -60.0,
            lat1: 30.0,
            lon2: 60.0,
            lat2: 30.0,
        },
    ]);
    v
}

#[test]
fn new_9_projections_and_presets_aliases_and_names() {
    assert_eq!(GeoProjection::builtin_names().len(), 51);
    for &name in GeoProjection::builtin_names() {
        let proj = GeoProjection::from_name(name, None, None)
            .unwrap_or_else(|| panic!("builtin name {name} failed to parse"));
        assert_eq!(proj.canonical_name(), name);
        assert_eq!(proj.name(), name);
    }

    // HEALPix
    for alias in ["healpix", "hpx"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(15.0), None),
            Some(GeoProjection::Healpix { center_lon: 15.0 })
        );
    }
    // Spilhaus
    assert_eq!(
        GeoProjection::from_name("spilhaus", None, None),
        Some(GeoProjection::Spilhaus)
    );
    // Oblique Mercator
    for alias in ["oblique_mercator", "omerc", "oblique-mercator"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(10.0), Some(45.0)),
            Some(GeoProjection::ObliqueMercator {
                center_lon: 10.0,
                center_lat: 45.0,
                azimuth_deg: 45.0,
            })
        );
    }
    // Natural Earth & Natural Earth II
    for alias in ["natural_earth", "ne1", "natearth"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(-20.0), None),
            Some(GeoProjection::NaturalEarth { center_lon: -20.0 })
        );
    }
    for alias in ["natural_earth2", "ne2", "natural_earth_ii", "natearth2"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(30.0), None),
            Some(GeoProjection::NaturalEarthII { center_lon: 30.0 })
        );
    }
    // Wagner IV & VII
    for alias in ["wagner4", "wag4", "wagner_iv"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(12.0), None),
            Some(GeoProjection::WagnerIV { center_lon: 12.0 })
        );
    }
    for alias in ["wagner7", "wag7", "wagner_vii"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(-12.0), None),
            Some(GeoProjection::WagnerVII { center_lon: -12.0 })
        );
    }
    // Bonne
    assert_eq!(
        GeoProjection::from_name("bonne", Some(5.0), None),
        Some(GeoProjection::Bonne {
            center_lon: 5.0,
            std_parallel: 40.0,
        })
    );
    assert_eq!(
        GeoProjection::from_name("bonne", Some(5.0), Some(45.0)),
        Some(GeoProjection::Bonne {
            center_lon: 5.0,
            std_parallel: 45.0,
        })
    );
    // Two-Point Equidistant
    for alias in ["tpeqd", "two_point_equidistant", "two-point-equidistant"] {
        assert_eq!(
            GeoProjection::from_name(alias, None, None),
            Some(GeoProjection::TwoPointEquidistant {
                lon1: -60.0,
                lat1: 30.0,
                lon2: 60.0,
                lat2: 30.0,
            })
        );
    }
    // Presets
    for alias in ["gall_peters", "peters", "gall-peters"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(0.0), None),
            Some(GeoProjection::CylindricalEqualArea {
                center_lon: 0.0,
                std_parallel: 45.0,
            })
        );
    }
    assert_eq!(
        GeoProjection::from_name("behrmann", Some(0.0), None),
        Some(GeoProjection::CylindricalEqualArea {
            center_lon: 0.0,
            std_parallel: 30.0,
        })
    );
    for alias in ["lambert_cylindrical", "cea"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(0.0), None),
            Some(GeoProjection::CylindricalEqualArea {
                center_lon: 0.0,
                std_parallel: 0.0,
            })
        );
    }
    for alias in ["hobo_dyer", "hobo-dyer", "hobodyer"] {
        assert_eq!(
            GeoProjection::from_name(alias, Some(10.0), None),
            Some(GeoProjection::CylindricalEqualArea {
                center_lon: 10.0,
                std_parallel: 37.5,
            })
        );
    }
    for alias in ["europp", "euro_pp", "euro-pp"] {
        assert_eq!(
            GeoProjection::from_name(alias, None, None),
            Some(GeoProjection::UTM {
                zone: 32,
                southern: false,
            })
        );
    }
    for alias in ["osgb", "osgb36", "british_national_grid", "bng"] {
        assert_eq!(
            GeoProjection::from_name(alias, None, None),
            Some(GeoProjection::TransverseMercator {
                center_lon: -2.0,
                center_lat: 49.0,
            })
        );
    }
}

#[test]
fn all_51_projections_bounds_boundaries_graticules_and_roundtrip() {
    let projs = all_51_projections();
    assert_eq!(projs.len(), 51);
    for proj in &projs[42..] {
        let proj = *proj;
        assert_eq!(proj.bounds(), projection_bounds(proj));
        let b = projection_boundary(proj);
        assert!(b.len() >= 5, "boundary too short for {proj:?}");
        assert_eq!(b.first(), b.last(), "boundary not closed for {proj:?}");
        let (xmin, xmax, ymin, ymax) = proj.bounds();
        assert!(xmin < xmax && ymin < ymax, "invalid bounds for {proj:?}");
        for p in &b {
            assert!(p[0].is_finite() && p[1].is_finite());
            assert!(
                p[0] >= xmin - 1e-6
                    && p[0] <= xmax + 1e-6
                    && p[1] >= ymin - 1e-6
                    && p[1] <= ymax + 1e-6,
                "boundary point out of bounds for {proj:?}: {p:?} vs ({xmin}, {xmax}, {ymin}, {ymax})"
            );
        }

        let lines = graticule_lines(proj, 30.0, 30.0);
        assert!(!lines.is_empty(), "empty graticules for {proj:?}");
        for line in &lines {
            assert!(line.len() >= 2);
            for p in line {
                assert!(
                    p[0] >= xmin - 1e-6
                        && p[0] <= xmax + 1e-6
                        && p[1] >= ymin - 1e-6
                        && p[1] <= ymax + 1e-6,
                    "graticule out of bounds for {proj:?}: {p:?} vs ({xmin}, {xmax}, {ymin}, {ymax})"
                );
            }
        }

        // Roundtrip via project_lonlat and unproject_xy
        let pts: &[(f64, f64)] = match proj {
            GeoProjection::ObliqueMercator {
                center_lon,
                center_lat,
                ..
            } => &[
                (center_lon, center_lat),
                (center_lon + 15.0, center_lat + 10.0),
                (center_lon - 20.0, center_lat - 12.0),
            ],
            _ => &[
                (-120.0, 35.0),
                (-60.0, -20.0),
                (0.0, 0.0),
                (25.0, 52.0),
                (135.0, -30.0),
                (100.0, 65.0),
            ],
        };
        for &(lon, lat) in pts {
            let [x, y] = project_lonlat(lon, lat, proj)
                .unwrap_or_else(|| panic!("project failed for {proj:?} at ({lon}, {lat})"));
            let (rlon, rlat) = unproject_xy(x, y, proj).unwrap_or_else(|| {
                panic!("unproject_xy failed for {proj:?} at ({x}, {y}) from ({lon}, {lat})")
            });
            let dlon = normalize_lon_keep_180(rlon - lon).abs();
            let dlat = (rlat - lat).abs();
            assert!(
                dlon < 1e-6 && dlat < 1e-6,
                "roundtrip mismatch for {proj:?}: ({lon}, {lat}) -> ({x}, {y}) -> ({rlon}, {rlat})"
            );
        }

        // Non-finite inputs return None gracefully
        assert!(project_lonlat(f64::NAN, 0.0, proj).is_none());
        assert!(project_lonlat(0.0, f64::INFINITY, proj).is_none());
        assert!(unproject_xy(f64::NAN, 0.0, proj).is_none());
        assert!(unproject_xy(0.0, f64::NEG_INFINITY, proj).is_none());
    }

    // Verify shifted center_lon roundtrip on pseudocylindrical variants
    for proj in [
        GeoProjection::NaturalEarth { center_lon: 30.0 },
        GeoProjection::NaturalEarthII { center_lon: -45.0 },
        GeoProjection::WagnerIV { center_lon: 120.0 },
        GeoProjection::WagnerVII { center_lon: -150.0 },
        GeoProjection::Healpix { center_lon: 60.0 },
        GeoProjection::Bonne {
            center_lon: -20.0,
            std_parallel: 40.0,
        },
    ] {
        let clon = proj.center_lon();
        let [x, y] = project_lonlat(clon, 0.0, proj).unwrap();
        assert!(
            x.abs() < 1e-12,
            "center_lon did not map to x=0 for {proj:?}"
        );
        let (rlon, rlat) = unproject_xy(x, y, proj).unwrap();
        assert!(normalize_lon_keep_180(rlon - clon).abs() < 1e-9);
        assert!(rlat.abs() < 1e-9);
    }

    // HEALPix splits high-latitude parallel cleanly into 4 polar lobes
    let hpx = GeoProjection::Healpix { center_lon: 0.0 };
    let par60: Vec<(f64, f64)> = (-180..=180).step_by(3).map(|l| (l as f64, 60.0)).collect();
    let segs = project_polyline_lonlat(&par60, hpx);
    assert_eq!(
        segs.len(),
        4,
        "HEALPix 60N parallel should split into 4 polar lobes"
    );

    // Spilhaus graticules split cleanly across the oblique antimeridian with no wrap chords
    let spil_grat = graticule_lines(GeoProjection::Spilhaus, 15.0, 15.0);
    assert!(!spil_grat.is_empty());
    for seg in &spil_grat {
        for w in seg.windows(2) {
            let dx = (w[1][0] - w[0][0]).abs();
            let dy = (w[1][1] - w[0][1]).abs();
            assert!(
                dx < 0.4 && dy < 0.4,
                "Spilhaus graticule seam chord detected: {:?} -> {:?}",
                w[0],
                w[1]
            );
        }
    }
}

#[test]
fn new_9_projections_serde_defaults() {
    let omerc: GeoProjection = serde_json::from_str(r#"{"ObliqueMercator":{}}"#).unwrap();
    assert_eq!(
        omerc,
        GeoProjection::ObliqueMercator {
            center_lon: 0.0,
            center_lat: 0.0,
            azimuth_deg: 45.0,
        }
    );
    let bonne: GeoProjection = serde_json::from_str(r#"{"Bonne":{}}"#).unwrap();
    assert_eq!(
        bonne,
        GeoProjection::Bonne {
            center_lon: 0.0,
            std_parallel: 40.0,
        }
    );
    let tpeqd: GeoProjection = serde_json::from_str(r#"{"TwoPointEquidistant":{}}"#).unwrap();
    assert_eq!(
        tpeqd,
        GeoProjection::TwoPointEquidistant {
            lon1: -60.0,
            lat1: 30.0,
            lon2: 60.0,
            lat2: 30.0,
        }
    );
    let hpx: GeoProjection = serde_json::from_str(r#"{"Healpix":{}}"#).unwrap();
    assert_eq!(hpx, GeoProjection::Healpix { center_lon: 0.0 });
    let spil: GeoProjection = serde_json::from_str(r#""Spilhaus""#).unwrap();
    assert_eq!(spil, GeoProjection::Spilhaus);
}

#[test]
fn curved_boundary_intersections_normals_and_tangents_exact() {
    // 1. Robinson: left/right limbs curve inward toward poles, normals tilt outward up/down
    let rob = geo_tick_labels_with_options(
        GeoProjection::Robinson,
        0.0,
        60.0,
        30.0,
        None,
        None,
        None,
        None,
        None,
        true,
        false,
    );
    let rob_60n_l = rob
        .iter()
        .find(|t| !t.is_lon && t.side == 2 && t.label == "60°N")
        .expect("Robinson 60N left tick");
    let rob_60n_r = rob
        .iter()
        .find(|t| !t.is_lon && t.side == 3 && t.label == "60°N")
        .expect("Robinson 60N right tick");
    let rob_60s_l = rob
        .iter()
        .find(|t| !t.is_lon && t.side == 2 && t.label == "60°S")
        .expect("Robinson 60S left tick");
    assert!((rob_60n_l.normal[0].hypot(rob_60n_l.normal[1]) - 1.0).abs() < 1e-9);
    assert!(rob_60n_l.normal[0] < -0.5 && rob_60n_l.normal[1] > 0.15);
    assert!(rob_60n_r.normal[0] > 0.5 && rob_60n_r.normal[1] > 0.15);
    assert!(rob_60s_l.normal[0] < -0.5 && rob_60s_l.normal[1] < -0.15);
    // Tangent must be orthogonal to outward normal
    let dot_rob =
        rob_60n_l.normal[0] * rob_60n_l.tangent[0] + rob_60n_l.normal[1] * rob_60n_l.tangent[1];
    assert!(dot_rob.abs() < 1e-9);

    // 2. Mollweide: ellipse boundary (x/a)^2 + (y/b)^2 == 1 with analytical outward normal
    let moll = geo_tick_labels_with_options(
        GeoProjection::Mollweide,
        0.0,
        60.0,
        30.0,
        None,
        None,
        None,
        None,
        None,
        true,
        false,
    );
    let a = 2.0 * SQRT_2;
    let b = SQRT_2;
    for t in moll.iter().filter(|t| !t.is_lon) {
        let ellipse_val = (t.x / a).powi(2) + (t.y / b).powi(2);
        assert!(
            (ellipse_val - 1.0).abs() < 1e-6,
            "Mollweide parallel {} not on exact ellipse: {}",
            t.label,
            ellipse_val
        );
        // Analytical normal proportional to (x / a^2, y / b^2)
        let gx = t.x / (a * a);
        let gy = t.y / (b * b);
        let gn = gx.hypot(gy);
        let expected = [gx / gn, gy / gn];
        assert!(
            (t.normal[0] - expected[0]).hypot(t.normal[1] - expected[1]) < 1e-3,
            "Mollweide normal mismatch at {}: {:?} vs {:?}",
            t.label,
            t.normal,
            expected
        );
    }

    // 3. Equal Earth: flat polar edges + smooth curved side limbs
    let eq = geo_tick_labels_with_options(
        GeoProjection::EqualEarth,
        0.0,
        60.0,
        30.0,
        None,
        None,
        None,
        None,
        None,
        true,
        false,
    );
    let eq_0_bot = eq
        .iter()
        .find(|t| t.is_lon && t.side == 0 && t.label == "0°")
        .expect("Equal Earth 0 bottom tick");
    assert!((eq_0_bot.normal[0]).abs() < 1e-6 && (eq_0_bot.normal[1] + 1.0).abs() < 1e-6);
    assert_eq!(eq_0_bot.priority, 3);

    // 4. Lambert Conformal Conic curved wedge: radial normals along curved bottom/top arcs
    let lcc = GeoProjection::LambertConformal {
        center_lon: -96.0,
        center_lat: 39.0,
        std_parallels: (33.0, 45.0),
    };
    let lcc_ticks = geo_tick_labels_with_options(
        lcc,
        0.0,
        15.0,
        10.0,
        None,
        None,
        Some((-125.0, -65.0)),
        Some((24.0, 50.0)),
        None,
        true,
        false,
    );
    let lcc_w_bot = lcc_ticks
        .iter()
        .find(|t| t.is_lon && t.side == 0 && t.label == "120°W")
        .expect("LCC 120W bottom tick");
    let lcc_e_bot = lcc_ticks
        .iter()
        .find(|t| t.is_lon && t.side == 0 && t.label == "75°W")
        .expect("LCC 75W bottom tick");
    assert!(lcc_w_bot.normal[0] < -0.1 && lcc_w_bot.normal[1] < -0.5);
    assert!(lcc_e_bot.normal[0] > 0.1 && lcc_e_bot.normal[1] < -0.5);
    assert!(lcc_w_bot.tangent_deg.abs() > 5.0);
    assert!(lcc_e_bot.tangent_deg.abs() > 5.0);

    // 5. North & South Polar Stereographic circles: exact radius & radial outward normals
    for proj in [
        GeoProjection::NorthPolarStereo { center_lon: 0.0 },
        GeoProjection::SouthPolarStereo { center_lon: 0.0 },
    ] {
        let blat = if matches!(proj, GeoProjection::NorthPolarStereo { .. }) {
            60.0
        } else {
            -60.0
        };
        let expected_r = (0.5 * 30.0_f64.to_radians()).tan();
        let pticks = geo_tick_labels_with_options(
            proj,
            0.0,
            45.0,
            15.0,
            None,
            None,
            None,
            None,
            Some(blat),
            true,
            false,
        );
        assert_eq!(pticks.len(), 8);
        for t in &pticks {
            let r = t.x.hypot(t.y);
            assert!((r - expected_r).abs() < 1e-9);
            assert!((t.normal[0] - t.x / r).abs() < 1e-9);
            assert!((t.normal[1] - t.y / r).abs() < 1e-9);
        }
    }

    // 6. Polar Stereo square frame (round_boundary == false): exact rectangle intersections
    let np_sq = geo_tick_labels_with_options(
        GeoProjection::NorthPolarStereo { center_lon: 0.0 },
        0.0,
        45.0,
        15.0,
        None,
        None,
        None,
        None,
        Some(60.0),
        false,
        false,
    );
    let (xmin, xmax, ymin, ymax) = projection_extent_bounds(
        GeoProjection::NorthPolarStereo { center_lon: 0.0 },
        0.0,
        None,
        None,
        Some(60.0),
    );
    assert!(!np_sq.is_empty());
    for t in &np_sq {
        let on_edge = (t.x - xmin).abs() < 1e-6
            || (t.x - xmax).abs() < 1e-6
            || (t.y - ymin).abs() < 1e-6
            || (t.y - ymax).abs() < 1e-6;
        assert!(on_edge, "square polar tick not on rect edge: {t:?}");
    }

    // 7. Orthographic tilted limb: exact unit-circle horizon intersection (r == 1.0)
    let ortho_tilted = geo_tick_labels_with_options(
        GeoProjection::Orthographic {
            center_lon: -30.0,
            center_lat: 35.0,
        },
        0.0,
        30.0,
        30.0,
        None,
        None,
        None,
        None,
        None,
        true,
        false,
    );
    assert!(ortho_tilted.iter().any(|t| t.is_lon));
    assert!(ortho_tilted.iter().any(|t| !t.is_lon));
    for t in &ortho_tilted {
        let r = t.x.hypot(t.y);
        assert!(
            (r - 1.0).abs() < 1e-6,
            "Orthographic tick {} not on unit limb: r={r}",
            t.label
        );
        assert!((t.normal[0] - t.x).abs() < 1e-5 && (t.normal[1] - t.y).abs() < 1e-5);
    }

    // 8. PlateCarree & Mercator rectangles: exact axis-aligned normals
    for proj in [GeoProjection::PlateCarree, GeoProjection::Mercator] {
        let rticks = geo_tick_labels_with_options(
            proj, 0.0, 60.0, 30.0, None, None, None, None, None, true, false,
        );
        assert!(
            rticks
                .iter()
                .any(|t| t.is_lon && t.side == 0 && t.normal == [0.0, -1.0])
        );
        assert!(
            rticks
                .iter()
                .any(|t| t.is_lon && t.side == 1 && t.normal == [0.0, 1.0])
        );
        assert!(
            rticks
                .iter()
                .any(|t| !t.is_lon && t.side == 2 && t.normal == [-1.0, 0.0])
        );
        assert!(
            rticks
                .iter()
                .any(|t| !t.is_lon && t.side == 3 && t.normal == [1.0, 0.0])
        );
    }
}

#[test]
fn geo_label_sides_parsing_explicit_lines_and_dms() {
    assert_eq!(
        GeoLabelSides::from_side_str("b", true),
        Some(GeoLabelSides::BOTTOM)
    );
    assert_eq!(
        GeoLabelSides::from_side_str("t", true),
        Some(GeoLabelSides::TOP)
    );
    assert_eq!(
        GeoLabelSides::from_side_str("bt", true),
        Some(GeoLabelSides::BOTTOM_TOP)
    );
    assert_eq!(
        GeoLabelSides::from_side_str("l", false),
        Some(GeoLabelSides::LEFT)
    );
    assert_eq!(
        GeoLabelSides::from_side_str("r", false),
        Some(GeoLabelSides::RIGHT)
    );
    assert_eq!(
        GeoLabelSides::from_side_str("lr", false),
        Some(GeoLabelSides::LEFT_RIGHT)
    );
    assert_eq!(
        GeoLabelSides::from_side_str("lrtb", true),
        Some(GeoLabelSides::ALL)
    );
    assert_eq!(
        GeoLabelSides::from_side_str("none", true),
        Some(GeoLabelSides::NONE)
    );
    assert_eq!(GeoLabelSides::from_side_str("invalid_xyz", true), None);

    // Explicit non-uniform parallels (tropics + polar circles) with DMS formatting
    let explicit_lats = [-66.5, -23.5, 0.0, 23.5, 66.5];
    let explicit_lons = [-120.5, 0.0, 120.5];
    let ticks = geo_tick_labels_with_options(
        GeoProjection::Robinson,
        0.0,
        30.0,
        30.0,
        Some(&explicit_lons),
        Some(&explicit_lats),
        None,
        None,
        None,
        true,
        true,
    );
    assert!(ticks.iter().any(|t| !t.is_lon && t.label == "23°30'N"));
    assert!(ticks.iter().any(|t| !t.is_lon && t.label == "66°30'S"));
    assert!(ticks.iter().any(|t| t.is_lon && t.label == "120°30'W"));

    // Minor graticules strictly between major lines
    let minor = minor_graticule_lines_with_explicit(
        GeoProjection::PlateCarree,
        0.0,
        60.0,
        30.0,
        Some(&explicit_lons),
        Some(&explicit_lats),
        None,
        None,
        None,
    );
    assert!(!minor.is_empty());

    // Priority ranking: cardinals (0, +/-90, 180) outrank 30/45 and 15/5
    assert_eq!(geo_tick_priority(0.0, true), 3);
    assert_eq!(geo_tick_priority(-90.0, true), 3);
    assert_eq!(geo_tick_priority(180.0, true), 3);
    assert_eq!(geo_tick_priority(30.0, true), 2);
    assert_eq!(geo_tick_priority(15.0, true), 1);
    assert_eq!(geo_tick_priority(5.0, true), 0);
}

#[test]
fn core_11_scientific_projections_tight_roundtrip_and_shifted_center() {
    let projs = [
        GeoProjection::EqualEarth,
        GeoProjection::Robinson,
        GeoProjection::Mollweide,
        GeoProjection::LambertConformal {
            center_lon: -96.0,
            center_lat: 39.0,
            std_parallels: (33.0, 45.0),
        },
        GeoProjection::LambertAzimuthalEqualArea {
            center_lon: 10.0,
            center_lat: 52.0,
        },
        GeoProjection::NorthPolarStereo { center_lon: -45.0 },
        GeoProjection::SouthPolarStereo { center_lon: 0.0 },
        GeoProjection::AlbersEqualArea {
            center_lon: -96.0,
            center_lat: 37.5,
            std_parallels: (29.5, 45.5),
        },
        GeoProjection::Mercator,
        GeoProjection::PlateCarree,
        GeoProjection::Orthographic {
            center_lon: 15.0,
            center_lat: 30.0,
        },
    ];

    for proj in projs {
        let centers: &[f64] = if proj.has_own_center_lon() {
            &[0.0]
        } else {
            &[0.0, -100.0, 120.0, 180.0]
        };
        for &clon in centers {
            let mut checked = 0usize;
            for lat_i in (-80..=80).step_by(10) {
                let lat = lat_i as f64;
                for lon_i in (-170..=170).step_by(20) {
                    let lon = lon_i as f64;
                    let Some([x, y]) = project_lonlat_shifted(lon, lat, proj, clon) else {
                        continue;
                    };
                    let Some((lon_b, lat_b)) = inverse_project_lonlat_shifted(x, y, proj, clon)
                    else {
                        panic!("inverse failed for {proj:?} (clon={clon}) at ({lon}, {lat})");
                    };
                    let mut dlon = (lon - lon_b).rem_euclid(360.0);
                    if dlon > 180.0 {
                        dlon -= 360.0;
                    }
                    let lat_err = (lat - lat_b).abs();
                    let lon_err = dlon.abs() * lat.to_radians().cos().max(1e-3);
                    assert!(
                        lat_err < 1e-6 && lon_err < 1e-6,
                        "round-trip error for {proj:?} (clon={clon}) at ({lon}, {lat}): got ({lon_b}, {lat_b}), err=({lon_err}, {lat_err})"
                    );
                    checked += 1;
                }
            }
            assert!(checked >= 50, "too few visible points checked for {proj:?}");
        }
    }
}
