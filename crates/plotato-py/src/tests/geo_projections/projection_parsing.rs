use super::*;

#[test]
fn parse_geo_projection_supports_all_eight_new_projections() {
    use crate::parse::parse_geo_projection;
    use plotato_core::GeoProjection;

    assert_eq!(
        parse_geo_projection("kav7", Some(15.0), None, None, None).unwrap(),
        GeoProjection::KavrayskiyVII { center_lon: 15.0 }
    );
    assert_eq!(
        parse_geo_projection("wintri", Some(-30.0), None, None, None).unwrap(),
        GeoProjection::WinkelTripel { center_lon: -30.0 }
    );
    assert_eq!(
        parse_geo_projection("npaeqd", Some(45.0), None, None, None).unwrap(),
        GeoProjection::NorthPolarAeqd { center_lon: 45.0 }
    );
    assert_eq!(
        parse_geo_projection("spaeqd", Some(-90.0), None, None, None).unwrap(),
        GeoProjection::SouthPolarAeqd { center_lon: -90.0 }
    );
    assert_eq!(
        parse_geo_projection("nplaea", None, None, None, None).unwrap(),
        GeoProjection::NorthPolarLaea { center_lon: 0.0 }
    );
    assert_eq!(
        parse_geo_projection("splaea", Some(120.0), None, None, None).unwrap(),
        GeoProjection::SouthPolarLaea { center_lon: 120.0 }
    );
    assert_eq!(
        parse_geo_projection("npgnom", Some(10.0), None, None, None).unwrap(),
        GeoProjection::NorthPolarGnomonic { center_lon: 10.0 }
    );
    assert_eq!(
        parse_geo_projection("spgnom", Some(-10.0), None, None, None).unwrap(),
        GeoProjection::SouthPolarGnomonic { center_lon: -10.0 }
    );
    assert!(parse_geo_projection("unknown_proj", None, None, None, None).is_err());

    let mut h = FigureHandle::subplots(
        1, 1, None, None, None, None, None, None, true, true, None, 100.0, None, None, None, None,
        None, None,
    )
    .unwrap();
    h.set_axes_projection_geo(
        0,
        "wintri",
        Some(20.0),
        None,
        Some(true),
        Some(true),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(matches!(
        h.spec.axes[0].projection,
        AxesProjection::Geo {
            projection: GeoProjection::WinkelTripel { center_lon },
            ..
        } if (center_lon - 20.0).abs() < 1e-12
    ));
}

#[test]
fn parse_geo_projection_supports_all_ten_new_regional_and_satellite_projections() {
    use crate::parse::parse_geo_projection;
    use plotato_core::GeoProjection;

    // 1. Lambert Conformal Conic
    for alias in ["lcc", "lambertconformal", "lambert_conformal"] {
        assert_eq!(
            parse_geo_projection(alias, Some(-96.0), Some(39.0), Some((30.0, 60.0)), None).unwrap(),
            GeoProjection::LambertConformal {
                center_lon: -96.0,
                center_lat: 39.0,
                std_parallels: (30.0, 60.0),
            }
        );
    }
    // 2. Albers Equal Area
    for alias in ["aea", "albers", "albersequalarea", "albers_equal_area"] {
        assert_eq!(
            parse_geo_projection(alias, Some(-95.0), Some(40.0), Some((29.5, 45.5)), None).unwrap(),
            GeoProjection::AlbersEqualArea {
                center_lon: -95.0,
                center_lat: 40.0,
                std_parallels: (29.5, 45.5),
            }
        );
    }
    // 3. Lambert Azimuthal Equal Area
    for alias in [
        "laea",
        "lambertazimuthalequalarea",
        "lambert_azimuthal_equal_area",
    ] {
        assert_eq!(
            parse_geo_projection(alias, Some(10.0), Some(52.0), None, None).unwrap(),
            GeoProjection::LambertAzimuthalEqualArea {
                center_lon: 10.0,
                center_lat: 52.0,
            }
        );
    }
    // 4. Azimuthal Equidistant
    for alias in ["aeqd", "azimuthalequidistant", "azimuthal_equidistant"] {
        assert_eq!(
            parse_geo_projection(alias, Some(-74.0), Some(40.7), None, None).unwrap(),
            GeoProjection::AzimuthalEquidistant {
                center_lon: -74.0,
                center_lat: 40.7,
            }
        );
    }
    // 5. Stereographic
    for alias in ["stere", "stereographic"] {
        assert_eq!(
            parse_geo_projection(alias, Some(0.0), Some(60.0), None, None).unwrap(),
            GeoProjection::Stereographic {
                center_lon: 0.0,
                center_lat: 60.0,
            }
        );
    }
    // 6. Gnomonic
    for alias in ["gnom", "gnomonic"] {
        assert_eq!(
            parse_geo_projection(alias, Some(15.0), Some(-30.0), None, None).unwrap(),
            GeoProjection::Gnomonic {
                center_lon: 15.0,
                center_lat: -30.0,
            }
        );
    }
    // 7. Transverse Mercator
    for alias in ["tmerc", "transversemercator", "transverse_mercator"] {
        assert_eq!(
            parse_geo_projection(alias, Some(-3.0), Some(55.0), None, None).unwrap(),
            GeoProjection::TransverseMercator {
                center_lon: -3.0,
                center_lat: 55.0,
            }
        );
    }
    // 8. Miller
    for alias in ["mill", "miller"] {
        assert_eq!(
            parse_geo_projection(alias, Some(180.0), None, None, None).unwrap(),
            GeoProjection::Miller { center_lon: 180.0 }
        );
    }
    // 9. Equidistant Conic
    for alias in ["eqdc", "equidistantconic", "equidistant_conic"] {
        assert_eq!(
            parse_geo_projection(alias, Some(20.0), Some(45.0), Some((35.0, 55.0)), None).unwrap(),
            GeoProjection::EquidistantConic {
                center_lon: 20.0,
                center_lat: 45.0,
                std_parallels: (35.0, 55.0),
            }
        );
    }
    // 10. Geostationary
    for alias in ["geos", "geostationary"] {
        assert_eq!(
            parse_geo_projection(alias, Some(-75.0), None, None, Some(35_786_000.0)).unwrap(),
            GeoProjection::Geostationary {
                center_lon: -75.0,
                satellite_height: 35_786_000.0,
            }
        );
    }

    // Validation errors
    assert!(parse_geo_projection("geos", None, None, None, Some(-100.0)).is_err());
    assert!(parse_geo_projection("lcc", None, None, Some((f64::NAN, 45.0)), None).is_err());
}

#[test]
fn configure_geo_polar_and_taylor_bindings() {
    use plotato_core::GeoProjection;

    let mut h = FigureHandle::subplots(
        1, 3, None, None, None, None, None, None, true, true, None, 120.0, None, None, None, None,
        None, None,
    )
    .unwrap();

    // 1. Geo: set_axes_projection_geo with all new kwargs + configure_geo post-creation
    h.set_axes_projection_geo(
        0,
        "lcc",
        Some(-96.0),
        Some(39.0),
        Some(true),
        Some(true),
        Some("#cce5ff"),
        Some("#e6e2d3"),
        Some(true),
        Some(true),
        Some((33.0, 45.0)),
        None,
        Some((-130.0, -60.0)),
        Some((20.0, 55.0)),
        None,
        Some(15.0),
        Some(10.0),
        Some(true),
        Some(true),
        Some(false),
        Some(true),
        Some(true),
        Some(false),
        Some(true),
        Some("#111111"),
        Some("#222222"),
        Some("#336699"),
        Some("#99ccff"),
        Some(true),
        Some("#777777"),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();

    match &h.spec.axes[0].projection {
        AxesProjection::Geo {
            projection,
            center_lon,
            lonlim,
            latlim,
            lon_step,
            lat_step,
            show_labels,
            show_lon_labels,
            show_lat_labels,
            dms,
            show_lakes,
            round_boundary,
            show_minor_graticules,
            coast_color,
            border_color,
            river_color,
            lake_color,
            show_innerborders,
            innerborders_color,
            ..
        } => {
            assert_eq!(
                *projection,
                GeoProjection::LambertConformal {
                    center_lon: -96.0,
                    center_lat: 39.0,
                    std_parallels: (33.0, 45.0),
                }
            );
            assert!((*center_lon - (-96.0)).abs() < 1e-12);
            assert_eq!(*lonlim, Some((-130.0, -60.0)));
            assert_eq!(*latlim, Some((20.0, 55.0)));
            assert_eq!(*lon_step, Some(15.0));
            assert_eq!(*lat_step, Some(10.0));
            assert!(*show_labels);
            assert_eq!(*show_lon_labels, Some(true));
            assert_eq!(*show_lat_labels, Some(false));
            assert!(*dms);
            assert!(*show_lakes);
            assert!(!*round_boundary);
            assert_eq!(*show_minor_graticules, Some(true));
            assert_eq!(coast_color.unwrap().to_hex(), "#111111");
            assert_eq!(border_color.unwrap().to_hex(), "#222222");
            assert_eq!(river_color.unwrap().to_hex(), "#336699");
            assert_eq!(lake_color.unwrap().to_hex(), "#99ccff");
            assert!(*show_innerborders);
            assert_eq!(innerborders_color.unwrap().to_hex(), "#777777");
        }
        other => panic!("expected Geo projection, got {other:?}"),
    }

    // Mutate via configure_geo without resetting projection
    h.configure_geo(
        0,
        Some(-100.0),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(50.0),
        Some(20.0),
        None,
        Some(false),
        None,
        Some(true),
        Some(false),
        Some(false),
        Some(true),
        Some(false),
        Some("#444444"),
        None,
        None,
        None,
        Some(false),
        None,
        Some("#555555"),
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();

    match &h.spec.axes[0].projection {
        AxesProjection::Geo {
            projection,
            center_lon,
            boundinglat,
            lon_step,
            show_labels,
            show_lat_labels,
            dms,
            show_lakes,
            round_boundary,
            show_minor_graticules,
            coast_color,
            show_innerborders,
            innerborders_color,
            ..
        } => {
            assert_eq!(
                *projection,
                GeoProjection::LambertConformal {
                    center_lon: -100.0,
                    center_lat: 39.0,
                    std_parallels: (33.0, 45.0),
                }
            );
            assert!((*center_lon - (-100.0)).abs() < 1e-12);
            assert_eq!(*boundinglat, Some(50.0));
            assert_eq!(*lon_step, Some(20.0));
            assert!(!*show_labels);
            assert_eq!(*show_lat_labels, Some(true));
            assert!(!*dms);
            assert!(!*show_lakes);
            assert!(*round_boundary);
            assert_eq!(*show_minor_graticules, Some(false));
            assert_eq!(coast_color.unwrap().to_hex(), "#444444");
            assert!(!*show_innerborders);
            assert_eq!(innerborders_color.unwrap().to_hex(), "#555555");
        }
        other => panic!("expected Geo projection, got {other:?}"),
    }
    // configure_geo on non-geo axes fails
    assert!(
        h.configure_geo(
            1, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            None, None, None, None,
        )
        .is_err()
    );

    // 2. Polar: configure_polar
    h.set_axes_projection_polar(1).unwrap();
    h.configure_polar(
        1,
        Some(90.0),
        Some(-1.0),
        Some((0.0, 180.0)),
        Some(-5.0),
        Some(45.0),
        Some(false),
        Some(true),
        Some(30.0),
        Some("Azimuth".into()),
        Some("Radius".into()),
    )
    .unwrap();
    let p = &h.spec.axes[1].config.polar;
    assert!((p.theta0_deg - 90.0).abs() < 1e-12);
    assert!((p.theta_dir - (-1.0)).abs() < 1e-12);
    assert_eq!(p.thetalim, Some((0.0, 180.0)));
    assert_eq!(p.r0, Some(-5.0));
    assert!((p.r_label_pos_deg - 45.0).abs() < 1e-12);
    assert!(!p.show_r_border);
    assert!(p.r_scale_log);
    assert_eq!(p.theta_step_deg, Some(30.0));
    assert_eq!(p.theta_label.as_deref(), Some("Azimuth"));
    assert_eq!(p.r_label.as_deref(), Some("Radius"));
    assert!(
        h.configure_polar(
            1,
            None,
            Some(0.0),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None
        )
        .is_err()
    );

    // 3. Taylor: Q1..Q4 + corr_ticks/theta_unit/corr_label + configure_taylor
    h.set_axes_projection_taylor(
        2,
        4,
        Some(2.5),
        Some(1.0),
        true,
        Some(vec![-0.5, 0.0, 0.5, 0.9, 0.99]),
        Some("deg".into()),
        Some("Pearson r".into()),
    )
    .unwrap();
    assert_eq!(
        h.spec.axes[2].projection,
        AxesProjection::Taylor {
            quadrant: 4,
            std_max: Some(2.5),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: vec![-0.5, 0.0, 0.5, 0.9, 0.99],
            theta_unit: Some("deg".into()),
            corr_label: Some("Pearson r".into()),
        }
    );
    h.configure_taylor(
        2,
        Some(3),
        Some(1.2),
        Some(false),
        Some(3.0),
        Some(vec![0.0, 0.7, 0.95]),
        Some("rad".into()),
        Some("Corr".into()),
    )
    .unwrap();
    assert_eq!(
        h.spec.axes[2].projection,
        AxesProjection::Taylor {
            quadrant: 3,
            std_max: Some(3.0),
            ref_std: Some(1.2),
            show_rmsd: false,
            corr_ticks: vec![0.0, 0.7, 0.95],
            theta_unit: Some("rad".into()),
            corr_label: Some("Corr".into()),
        }
    );
    assert!(
        h.configure_taylor(2, Some(0), None, None, None, None, None, None)
            .is_err()
    );
    assert!(
        h.configure_taylor(1, Some(1), None, None, None, None, None, None)
            .is_err()
    );
}
