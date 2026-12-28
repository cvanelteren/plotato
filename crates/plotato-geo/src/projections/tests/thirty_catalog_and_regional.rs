use super::*;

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
