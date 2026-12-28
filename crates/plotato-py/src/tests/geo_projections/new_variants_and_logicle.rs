use super::*;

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
