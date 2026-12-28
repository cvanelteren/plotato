use super::*;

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
