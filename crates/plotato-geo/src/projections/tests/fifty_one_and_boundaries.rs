use super::*;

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
