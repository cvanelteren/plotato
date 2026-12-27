use super::super::*;
use plotato_core::{AxesProjection, ScaleKind};
use pyo3::types::PyDict;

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

#[test]
fn parse_geo_projection_supports_all_12_new_variants_and_innerborders() {
    use crate::parse::{GeoProjectionExtra, parse_geo_projection_with_extra};
    use plotato_core::GeoProjection;

    assert_eq!(
        parse_geo_projection_with_extra(
            "rotpole",
            None,
            None,
            None,
            None,
            GeoProjectionExtra {
                pole_lon: Some(15.0),
                pole_lat: Some(42.0),
                central_rotated_lon: Some(5.0),
                ..Default::default()
            },
        )
        .unwrap(),
        GeoProjection::RotatedPole {
            pole_lon: 15.0,
            pole_lat: 42.0,
            central_rotated_lon: 5.0,
        }
    );

    assert_eq!(
        parse_geo_projection_with_extra(
            "utm",
            None,
            None,
            None,
            None,
            GeoProjectionExtra {
                zone: Some(33),
                southern: Some(true),
                ..Default::default()
            },
        )
        .unwrap(),
        GeoProjection::UTM {
            zone: 33,
            southern: true,
        }
    );

    assert_eq!(
        parse_geo_projection_with_extra(
            "nsper",
            Some(-75.0),
            Some(40.0),
            None,
            Some(2_000_000.0),
            GeoProjectionExtra::default(),
        )
        .unwrap(),
        GeoProjection::NearsidePerspective {
            center_lon: -75.0,
            center_lat: 40.0,
            satellite_height: 2_000_000.0,
        }
    );

    assert_eq!(
        parse_geo_projection_with_extra(
            "cea",
            Some(10.0),
            None,
            None,
            None,
            GeoProjectionExtra {
                std_parallel: Some(30.0),
                ..Default::default()
            },
        )
        .unwrap(),
        GeoProjection::CylindricalEqualArea {
            center_lon: 10.0,
            std_parallel: 30.0,
        }
    );
    assert_eq!(
        parse_geo_projection_with_extra(
            "behrmann",
            None,
            None,
            None,
            None,
            GeoProjectionExtra::default(),
        )
        .unwrap(),
        GeoProjection::CylindricalEqualArea {
            center_lon: 0.0,
            std_parallel: 30.0,
        }
    );
    assert_eq!(
        parse_geo_projection_with_extra(
            "peters",
            None,
            None,
            None,
            None,
            GeoProjectionExtra::default(),
        )
        .unwrap(),
        GeoProjection::CylindricalEqualArea {
            center_lon: 0.0,
            std_parallel: 45.0,
        }
    );

    // Validation errors
    assert!(
        parse_geo_projection_with_extra(
            "utm",
            None,
            None,
            None,
            None,
            GeoProjectionExtra {
                zone: Some(61),
                ..Default::default()
            },
        )
        .is_err()
    );
    assert!(
        parse_geo_projection_with_extra(
            "cea",
            None,
            None,
            None,
            None,
            GeoProjectionExtra {
                std_parallel: Some(90.0),
                ..Default::default()
            },
        )
        .is_err()
    );

    // Every built-in projection name parses cleanly
    for name in plotato_geo::GeoProjection::builtin_names() {
        assert!(
            parse_geo_projection_with_extra(
                name,
                None,
                None,
                None,
                None,
                GeoProjectionExtra::default(),
            )
            .is_ok(),
            "failed to parse built-in projection {name}"
        );
    }
}

#[test]
fn pyo3_geo_wave7_basemaps_choropleths_carto_and_helpers() {
    // 1. Module-level Geo utility helpers
    assert_eq!(
        available_basemaps(),
        vec![
            "physical",
            "dark",
            "minimal",
            "voyager",
            "ocean",
            "blueprint"
        ]
    );
    assert!((haversine_km(0.0, 0.0, 0.0, 0.0)).abs() < 1e-12);
    let lon_nyc_km = haversine_km(-0.1276, 51.5072, -74.0060, 40.7128);
    assert!(
        (5540.0..=5600.0).contains(&lon_nyc_km),
        "expected ~5570 km London->NYC, got {lon_nyc_km}"
    );
    let countries = builtin_countries();
    assert!(
        countries.len() >= 177,
        "expected >= 177 bundled countries, got {}",
        countries.len()
    );
    assert!(
        countries
            .iter()
            .any(|(a3, a2, _)| a3 == "USA" && a2 == "US")
    );
    assert!(
        countries
            .iter()
            .any(|(a3, a2, _)| a3 == "FRA" && a2 == "FR")
    );
    assert!(
        countries
            .iter()
            .any(|(a3, a2, _)| a3 == "NOR" && a2 == "NO")
    );

    // 2. BasemapPreset parsing via set_basemap and configure_geo(..., basemap=...)
    let mut h = FigureHandle::from_spec(
        plotato_core::FigureSpec::subplots(2, 2)
            .with_size_in(11.0, 6.5)
            .with_dpi(100.0),
    );
    for id in 0..3 {
        h.set_axes_projection_geo(
            id, "robinson", None, None, None, None, None, None, None, None, None, None, None, None,
            None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            None, None, None, None,
        )
        .unwrap();
    }
    h.set_axes_projection_globe(3, None, None, None, None, None, None, None, None, None)
        .unwrap();

    for alias in [
        "physical",
        "atlas",
        "dark",
        "dark_matter",
        "minimal",
        "positron",
        "voyager",
        "editorial",
        "ocean",
        "marine",
        "blueprint",
        "cyanotype",
    ] {
        h.set_basemap(0, alias).unwrap();
    }
    assert!(h.set_basemap(0, "not_a_real_basemap").is_err());

    h.set_basemap(0, "voyager").unwrap();
    let voyager_style = plotato_core::BasemapPreset::Voyager.style();
    assert_eq!(
        h.spec.axes[0].config.facecolor,
        Some(voyager_style.ocean_color)
    );
    match &h.spec.axes[0].projection {
        AxesProjection::Geo {
            land_color,
            ocean_color,
            show_coastlines,
            show_borders,
            show_lakes,
            show_rivers,
            ..
        } => {
            assert_eq!(*land_color, Some(voyager_style.land_color));
            assert_eq!(*ocean_color, Some(voyager_style.ocean_color));
            assert!(*show_coastlines);
            assert!(*show_borders);
            assert!(*show_lakes);
            assert!(*show_rivers);
        }
        other => panic!("expected Geo projection, got {other:?}"),
    }

    // Globe3D basemap support
    h.set_basemap(3, "blueprint").unwrap();
    let bp_style = plotato_core::BasemapPreset::Blueprint.style();
    match &h.spec.axes[3].projection {
        AxesProjection::Globe3D {
            land_color,
            ocean_color,
            show_borders,
            show_rivers,
            ..
        } => {
            assert_eq!(*land_color, bp_style.land_color);
            assert_eq!(*ocean_color, bp_style.ocean_color);
            assert!(*show_borders);
            assert!(*show_rivers);
        }
        other => panic!("expected Globe3D projection, got {other:?}"),
    }

    // configure_geo with basemap + explicit override precedence
    h.configure_geo(
        1,
        None,
        None,
        None,
        Some("#010203"),
        None,
        Some(false),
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
        Some("dark"),
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let dark_style = plotato_core::BasemapPreset::Dark.style();
    match &h.spec.axes[1].projection {
        AxesProjection::Geo {
            land_color,
            ocean_color,
            show_borders,
            show_coastlines,
            ..
        } => {
            assert_eq!(*land_color, Some(dark_style.land_color));
            assert_eq!(ocean_color.unwrap().to_hex(), "#010203");
            assert!(!*show_borders);
            assert!(*show_coastlines);
        }
        other => panic!("expected Geo projection, got {other:?}"),
    }
    assert!(
        h.configure_geo(
            1,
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
            Some("unknown_preset"),
            None,
            None,
            None,
            None,
            None,
        )
        .is_err()
    );

    // 3. Country choropleth
    let (vmin, vmax) = h
        .add_country_choropleth(
            0,
            vec![
                "USA".into(),
                "FR".into(),
                "UK".into(),
                "Holland".into(),
                "NOR".into(),
            ],
            vec![10.0, 25.0, 40.0, 30.0, 50.0],
            Some("YlGnBu"),
            None,
            None,
            Some("#ffffff"),
            Some(0.4),
            Some(0.92),
            Some("#e0dcd4"),
            Some(0.85),
            Some(2),
        )
        .unwrap();
    assert_eq!((vmin, vmax), (10.0, 50.0));
    assert!(h.spec.axes[0].patches.len() >= 177);
    // Validation errors
    assert!(
        h.add_country_choropleth(
            0,
            vec!["USA".into()],
            vec![1.0, 2.0],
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
        .is_err()
    );
    assert!(
        h.add_country_choropleth(
            0,
            vec!["USA".into()],
            vec![1.0],
            Some("NoSuchColormap"),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .is_err()
    );
    assert!(
        h.add_country_choropleth(
            0,
            vec!["USA".into()],
            vec![1.0],
            None,
            None,
            None,
            None,
            Some(-1.0),
            None,
            None,
            None,
            None,
        )
        .is_err()
    );

    // 4. GeoJSON choropleth
    let geojson = r#"{
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"temp": 12.5},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[-10, 40], [0, 40], [0, 50], [-10, 50], [-10, 40]]]
                    }
                },
                {
                    "type": "Feature",
                    "properties": {"temp": 27.5},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[0, 40], [10, 40], [10, 50], [0, 50], [0, 40]]]
                    }
                },
                {
                    "type": "Feature",
                    "properties": {"temp": null},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[10, 40], [20, 40], [20, 50], [10, 50], [10, 40]]]
                    }
                }
            ]
        }"#;
    let (gmin, gmax) = h
        .add_geojson_choropleth(
            1,
            geojson,
            "temp",
            Some("Plasma"),
            None,
            None,
            Some("#222222"),
            Some(0.6),
            Some(0.9),
            Some("#333842"),
            Some(1.0),
            Some(3),
        )
        .unwrap();
    assert_eq!((gmin, gmax), (12.5, 27.5));
    assert_eq!(h.spec.axes[1].patches.len(), 3);
    assert!(
        h.add_geojson_choropleth(
            1,
            "{bad json",
            "temp",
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
        .is_err()
    );

    // 5. Great-circle route (trans-Pacific antimeridian crossing)
    let dist = h
        .add_great_circle(
            2,
            139.69,
            35.69,
            -122.42,
            37.77,
            Some("#e11d48"),
            Some(2.0),
            Some("--"),
            Some(0.95),
            Some(96),
            Some(2),
            Some(8.0),
            Some(true),
            Some(32.0),
            Some("TYO -> SFO".into()),
            Some(10),
        )
        .unwrap();
    assert!((dist - haversine_km(139.69, 35.69, -122.42, 37.77)).abs() < 1e-9);
    assert!(dist > 8000.0 && dist < 8500.0);
    // Split across antimeridian => >= 2 line segments + 1 endpoint scatter, plus 2 arrowheads
    assert!(h.spec.axes[2].series.len() >= 3);
    assert_eq!(h.spec.axes[2].patches.len(), 2);
    assert!(
        h.add_great_circle(
            2, 0.0, 95.0, 10.0, 10.0, None, None, None, None, None, None, None, None, None, None,
            None,
        )
        .is_err()
    );

    // 6. Tissot indicatrices
    let patches_before = h.spec.axes[2].patches.len();
    let emitted = h
        .add_tissot(
            2,
            vec![-120.0, 0.0, 120.0],
            vec![-30.0, 0.0, 45.0],
            600.0,
            Some("#f59e0b"),
            Some("#78350f"),
            Some(0.8),
            Some(0.4),
            Some(48),
            Some(4),
        )
        .unwrap();
    assert_eq!(emitted, 3);
    assert_eq!(h.spec.axes[2].patches.len(), patches_before + 3);
    assert!(
        h.add_tissot(
            2,
            vec![0.0, 10.0],
            vec![0.0],
            500.0,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .is_err()
    );
    assert!(
        h.add_tissot(
            2,
            vec![0.0],
            vec![0.0],
            -10.0,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .is_err()
    );

    // 7. North arrow
    h.add_north_arrow(
        2,
        Some(0.92),
        Some(0.85),
        Some(0.11),
        Some("N".into()),
        Some("#0f172a"),
        Some("#f8fafc"),
    )
    .unwrap();
    assert_eq!(h.spec.axes[2].insets.len(), 1);
    assert_eq!(h.spec.axes[2].insets[0].axes.patches.len(), 2);
    assert_eq!(h.spec.axes[2].insets[0].axes.annotations.len(), 1);
    assert!(
        h.add_north_arrow(2, None, None, Some(0.0), None, None, None)
            .is_err()
    );

    // 8. Geodesic scalebar (auto km + explicit miles)
    let auto_km = h
        .add_geo_scalebar(
            2,
            Some(0.06),
            Some(0.06),
            None,
            Some("km"),
            Some("#0f172a"),
            Some("#ffffff"),
            Some(4),
        )
        .unwrap();
    assert!(auto_km > 0.0 && auto_km.is_finite());
    assert_eq!(h.spec.axes[2].insets.len(), 2);

    let explicit_mi = h
        .add_geo_scalebar(0, None, None, Some(500.0), Some("mi"), None, None, Some(2))
        .unwrap();
    assert!((explicit_mi - 500.0).abs() < 1e-12);
    assert!(
        h.spec.axes[0].insets[0]
            .axes
            .annotations
            .iter()
            .any(|a| a.text.contains("500 mi"))
    );
    assert!(
        h.add_geo_scalebar(0, None, None, None, Some("furlongs"), None, None, None)
            .is_err()
    );
    assert!(
        h.add_geo_scalebar(0, None, None, Some(-50.0), None, None, None, None)
            .is_err()
    );

    // 9. End-to-end SVG + PDF export verification
    Python::initialize();
    Python::attach(|py| {
        let svg = h.to_svg(py).unwrap();
        assert!(svg.contains("<svg"));
        assert!(svg.contains("500 mi"));
        let pdf = h.to_pdf(py, true).unwrap();
        assert!(pdf.as_bytes().starts_with(b"%PDF-"));
    });
}

#[test]
fn parse_logicle_scale_and_new_geo_projections() {
    use crate::parse::{GeoProjectionExtra, parse_geo_projection_with_extra, parse_scale_kind};
    use plotato_core::GeoProjection;

    Python::initialize();
    Python::attach(|py| {
        // 1. Logicle / biexponential scale parsing
        let s1 = "logicle".into_pyobject(py).unwrap().into_any();
        assert_eq!(parse_scale_kind(&s1).unwrap(), ScaleKind::logicle_default());
        let s2 = "biexponential".into_pyobject(py).unwrap().into_any();
        assert_eq!(parse_scale_kind(&s2).unwrap(), ScaleKind::logicle_default());

        let d = PyDict::new(py);
        d.set_item("kind", "logicle").unwrap();
        d.set_item("t", 100_000.0).unwrap();
        d.set_item("w", 0.6).unwrap();
        d.set_item("m", 5.0).unwrap();
        d.set_item("a", 0.2).unwrap();
        assert_eq!(
            parse_scale_kind(d.as_any()).unwrap(),
            ScaleKind::Logicle {
                t: 100_000.0,
                w: 0.6,
                m: 5.0,
                a: 0.2,
            }
        );

        let tup = ("biexponential", 50_000.0, 0.4, 4.0, 0.0)
            .into_pyobject(py)
            .unwrap()
            .into_any();
        assert_eq!(
            parse_scale_kind(&tup).unwrap(),
            ScaleKind::Logicle {
                t: 50_000.0,
                w: 0.4,
                m: 4.0,
                a: 0.0,
            }
        );

        // Invalid logicle parameter rejection
        let bad = PyDict::new(py);
        bad.set_item("kind", "logicle").unwrap();
        bad.set_item("t", -10.0).unwrap();
        assert!(parse_scale_kind(bad.as_any()).is_err());
    });

    // 2. All 15 new geo projections & presets with optional parameters
    let avail = available_geo_projections();
    for expected in [
        "healpix",
        "spilhaus",
        "oblique_mercator",
        "natural_earth",
        "natural_earth2",
        "wagner4",
        "wagner7",
        "bonne",
        "two_point_equidistant",
        "gall_peters",
        "behrmann",
        "lambert_cylindrical",
        "hobo_dyer",
        "europp",
        "osgb",
    ] {
        assert!(
            avail.contains(&expected.to_string()),
            "missing '{expected}' in available_geo_projections()"
        );
    }

    assert_eq!(
        parse_geo_projection_with_extra(
            "omerc",
            Some(12.0),
            Some(46.0),
            None,
            None,
            GeoProjectionExtra {
                azimuth_deg: Some(30.0),
                ..Default::default()
            },
        )
        .unwrap(),
        GeoProjection::ObliqueMercator {
            center_lon: 12.0,
            center_lat: 46.0,
            azimuth_deg: 30.0,
        }
    );

    assert_eq!(
        parse_geo_projection_with_extra(
            "bonne",
            Some(10.0),
            None,
            None,
            None,
            GeoProjectionExtra {
                std_parallel: Some(50.0),
                ..Default::default()
            },
        )
        .unwrap(),
        GeoProjection::Bonne {
            center_lon: 10.0,
            std_parallel: 50.0,
        }
    );

    assert_eq!(
        parse_geo_projection_with_extra(
            "tpeqd",
            None,
            None,
            None,
            None,
            GeoProjectionExtra {
                lon1: Some(-74.0),
                lat1: Some(40.7),
                lon2: Some(139.7),
                lat2: Some(35.7),
                ..Default::default()
            },
        )
        .unwrap(),
        GeoProjection::TwoPointEquidistant {
            lon1: -74.0,
            lat1: 40.7,
            lon2: 139.7,
            lat2: 35.7,
        }
    );

    for alias in [
        "healpix",
        "spilhaus",
        "oblique_mercator",
        "omerc",
        "natural_earth",
        "ne1",
        "natural_earth2",
        "ne2",
        "wagner4",
        "wagner7",
        "bonne",
        "tpeqd",
        "gall_peters",
        "behrmann",
        "lambert_cylindrical",
        "hobo_dyer",
        "europp",
        "osgb",
    ] {
        assert!(
            parse_geo_projection_with_extra(
                alias,
                None,
                None,
                None,
                None,
                GeoProjectionExtra::default(),
            )
            .is_ok(),
            "failed to parse geo projection alias '{alias}'"
        );
    }
}
