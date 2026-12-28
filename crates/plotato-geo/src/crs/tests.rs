use super::*;

#[test]
fn authoritative_wgs84_reference_coordinates_match_sub_millimeter() {
    // Authoritative PROJ / pyproj 3.7.1 WGS84 reference coordinates
    let cases: &[(&str, InputCrs, f64, f64, f64, f64)] = &[
        (
            "Eiffel Tower (UTM 31N)",
            InputCrs::from_epsg(32631).unwrap(),
            2.294481,
            48.858370,
            448_250.576_820,
            5_411_951.588_030,
        ),
        (
            "London (UTM 30N)",
            InputCrs::from_epsg(32630).unwrap(),
            -0.127758,
            51.507351,
            699_319.362_287,
            5_710_158.424_592,
        ),
        (
            "Sydney Opera House (UTM 56S)",
            InputCrs::from_epsg(32756).unwrap(),
            151.215297,
            -33.856784,
            334_900.261_292,
            6_252_290.522_406,
        ),
        (
            "Equator Zone 1N",
            InputCrs::from_epsg(32601).unwrap(),
            -177.0,
            0.0,
            500_000.0,
            0.0,
        ),
        (
            "High North Tromso (UTM 33N)",
            InputCrs::from_epsg(32633).unwrap(),
            18.955324,
            69.649205,
            653_422.081_360,
            7_731_721.699_846,
        ),
        (
            "New York (WebMercator)",
            InputCrs::from_epsg(3857).unwrap(),
            -74.0060,
            40.7128,
            -8_238_310.235_647,
            4_970_071.579_142,
        ),
        (
            "Greenland Summit (EPSG:3413)",
            InputCrs::from_epsg(3413).unwrap(),
            -38.46,
            72.58,
            216_534.546_403,
            -1_888_774.828_224,
        ),
        (
            "North Pole (EPSG:3413)",
            InputCrs::from_epsg(3413).unwrap(),
            -45.0,
            90.0,
            0.0,
            0.0,
        ),
        (
            "McMurdo Station (EPSG:3031)",
            InputCrs::from_epsg(3031).unwrap(),
            166.6667,
            -77.8419,
            305_746.584_092,
            -1_290_049.621_049,
        ),
        (
            "South Pole (EPSG:3031)",
            InputCrs::from_epsg(3031).unwrap(),
            0.0,
            -90.0,
            0.0,
            0.0,
        ),
        (
            "Brussels (EPSG:3035 LAEA Europe)",
            InputCrs::from_epsg(3035).unwrap(),
            4.3517,
            50.8503,
            3_923_672.021_212,
            3_097_434.536_659,
        ),
        (
            "Amsterdam (EPSG:3035 LAEA Europe)",
            InputCrs::from_epsg(3035).unwrap(),
            4.9041,
            52.3676,
            3_974_221.271_532,
            3_263_047.394_556,
        ),
        (
            "Kansas (EPSG:5070 CONUS Albers)",
            InputCrs::from_epsg(5070).unwrap(),
            -98.4842,
            39.0119,
            -213_089.885_977,
            1_779_029.171_275,
        ),
        (
            "New York (EPSG:5070 CONUS Albers)",
            InputCrs::from_epsg(5070).unwrap(),
            -74.0060,
            40.7128,
            1_826_303.968_843,
            2_179_112.026_635,
        ),
        (
            "Paris (EPSG:2154 Lambert-93)",
            InputCrs::from_epsg(2154).unwrap(),
            2.3522,
            48.8566,
            652_469.022_710,
            6_862_035.259_422,
        ),
        (
            "Ottawa (EPSG:3347 Statistics Canada Lambert)",
            InputCrs::from_epsg(3347).unwrap(),
            -75.6972,
            45.4215,
            7_471_241.788_502,
            1_190_644.009_620,
        ),
        (
            "London (EPSG:27700 BNG WGS84)",
            InputCrs::from_epsg(27700).unwrap(),
            -0.127758,
            51.507351,
            529_931.517_389,
            180_453.080_139,
        ),
        (
            "Chicago (LCC-1SP with k0)",
            InputCrs::LambertConformalConic {
                lon0: -90.0,
                lat0: 45.0,
                lat1: 45.0,
                lat2: 45.0,
                k0: 0.9999,
                false_easting: 500_000.0,
                false_northing: 100_000.0,
            },
            -87.6298,
            41.8781,
            696_985.692_411,
            -244_100.082_108,
        ),
    ];

    for &(name, crs, lon, lat, exp_x, exp_y) in cases {
        let (x, y) = crs
            .forward(lon, lat)
            .unwrap_or_else(|| panic!("{name}: forward returned None"));
        let err_m = (x - exp_x).hypot(y - exp_y);
        assert!(
            err_m < 1e-3,
            "{name}: forward error {err_m:.6} m >= 1 mm (got ({x:.6}, {y:.6}), expected ({exp_x:.6}, {exp_y:.6}))"
        );

        let (rt_lon, rt_lat) = crs
            .inverse(x, y)
            .unwrap_or_else(|| panic!("{name}: inverse returned None"));
        let lat_err = (rt_lat - lat).abs();
        assert!(
            lat_err < 1e-8,
            "{name}: inverse lat error {lat_err:.3e} deg"
        );
        if lat.abs() < 89.999 {
            let lon_err = wrap_lon_180(rt_lon - lon).abs();
            assert!(
                lon_err < 1e-8,
                "{name}: inverse lon error {lon_err:.3e} deg"
            );
        }
    }
}

#[test]
fn utm_rejects_opposite_hemisphere_and_roundtrips_all_60_zones() {
    let utm31n = InputCrs::Utm {
        zone: 31,
        south: false,
    };
    // Opposite side of Earth (lon = -177 is 180 deg from lon0 = +3) must return None!
    assert!(utm31n.forward(-177.0, 48.0).is_none());
    assert!(utm31n.forward(100.0, 0.0).is_none());

    for zone in 1..=60u8 {
        let lon0 = (zone as f64) * 6.0 - 183.0;
        for south in [false, true] {
            let crs = InputCrs::Utm { zone, south };
            let lat = if south { -42.5 } else { 52.3 };
            for dlon in [-2.8, 0.0, 2.8] {
                let lon = wrap_lon_180(lon0 + dlon);
                let (x, y) = crs.forward(lon, lat).unwrap();
                let (lon2, lat2) = crs.inverse(x, y).unwrap();
                assert!(
                    wrap_lon_180(lon2 - lon).abs() < 1e-9,
                    "zone {zone} south={south} lon roundtrip failed"
                );
                assert!(
                    (lat2 - lat).abs() < 1e-9,
                    "zone {zone} south={south} lat roundtrip failed"
                );
            }
        }
    }
}

#[test]
fn parse_epsg_wkt_proj4_and_rejects_unknown_projected() {
    assert_eq!(InputCrs::parse("EPSG:4326"), Some(InputCrs::Geographic));
    assert_eq!(InputCrs::parse("CRS:84"), Some(InputCrs::Geographic));
    assert_eq!(InputCrs::parse("epsg:3857"), Some(InputCrs::WebMercator));
    assert_eq!(
        InputCrs::parse("EPSG:32631"),
        Some(InputCrs::Utm {
            zone: 31,
            south: false
        })
    );
    assert_eq!(
        InputCrs::parse("EPSG:32756"),
        Some(InputCrs::Utm {
            zone: 56,
            south: true
        })
    );
    assert_eq!(InputCrs::parse("EPSG:3413"), Some(InputCrs::EPSG_3413));
    assert_eq!(InputCrs::parse("EPSG:3031"), Some(InputCrs::EPSG_3031));

    // WKT1 UTM 31N with nested GEOGCS EPSG:4326
    let utm_wkt = r#"PROJCS["WGS 84 / UTM zone 31N",GEOGCS["WGS 84",DATUM["WGS_1984"],AUTHORITY["EPSG","4326"]],PROJECTION["Transverse_Mercator"],AUTHORITY["EPSG","32631"]]"#;
    assert_eq!(
        InputCrs::parse(utm_wkt),
        Some(InputCrs::Utm {
            zone: 31,
            south: false
        })
    );

    // WKT2 with ID["EPSG",3031]
    let wkt2_3031 = r#"PROJCRS["WGS 84 / Antarctic Polar Stereographic",BASEGEOGCRS["WGS 84",ID["EPSG",4326]],ID["EPSG",3031]]"#;
    assert_eq!(InputCrs::parse(wkt2_3031), Some(InputCrs::EPSG_3031));

    // Built-in regional projected EPSG codes
    assert_eq!(InputCrs::parse("EPSG:3035"), Some(InputCrs::EPSG_3035));
    assert_eq!(InputCrs::parse("EPSG:5070"), Some(InputCrs::EPSG_5070));
    assert_eq!(InputCrs::parse("EPSG:2154"), Some(InputCrs::EPSG_2154));
    assert_eq!(InputCrs::parse("EPSG:3347"), Some(InputCrs::EPSG_3347));
    assert_eq!(InputCrs::parse("EPSG:27700"), Some(InputCrs::EPSG_27700));

    // WKT1 with EPSG:2154 parses to Lambert-93
    let lcc_wkt = r#"PROJCS["RGF93 / Lambert-93",GEOGCS["WGS 84",DATUM["WGS_1984"],AUTHORITY["EPSG","4326"]],PROJECTION["Lambert_Conformal_Conic_2SP"],AUTHORITY["EPSG","2154"]]"#;
    assert_eq!(InputCrs::from_wkt(lcc_wkt), Some(InputCrs::EPSG_2154));

    // Unknown projected WKT containing nested GEOGCS["WGS 84", AUTHORITY["EPSG","4326"]] MUST return None!
    let swiss_wkt = r#"PROJCS["CH1903+ / LV95",GEOGCS["WGS 84",DATUM["WGS_1984"],AUTHORITY["EPSG","4326"]],PROJECTION["Hotine_Oblique_Mercator_Azimuth_Center"],AUTHORITY["EPSG","2056"]]"#;
    assert_eq!(InputCrs::parse(swiss_wkt), None);

    // Unknown projected EPSG codes and CF rotated pole MUST return None!
    assert_eq!(InputCrs::parse("EPSG:2056"), None);
    assert_eq!(InputCrs::parse("rotated_latitude_longitude"), None);
    assert_eq!(InputCrs::parse(""), None);

    // Parameterized ESRI/OGC WKT1/WKT2 parsing without top-level EPSG code
    let laea_prj = r#"PROJCS["ETRS89_LAEA_Europe",GEOGCS["GCS_ETRS_1989",DATUM["D_ETRS_1989",SPHEROID["GRS_1980",6378137,298.257222101]],PRIMEM["Greenwich",0],UNIT["Degree",0.017453292519943295]],PROJECTION["Lambert_Azimuthal_Equal_Area"],PARAMETER["latitude_of_center",52],PARAMETER["longitude_of_center",10],PARAMETER["false_easting",4321000],PARAMETER["false_northing",3210000],UNIT["Meter",1]]"#;
    assert_eq!(InputCrs::from_wkt(laea_prj), Some(InputCrs::EPSG_3035));

    let albers_prj = r#"PROJCS["NAD_1983_Contiguous_USA_Albers",GEOGCS["GCS_North_American_1983",DATUM["D_North_American_1983",SPHEROID["GRS_1980",6378137,298.257222101]],PRIMEM["Greenwich",0],UNIT["Degree",0.017453292519943295]],PROJECTION["Albers"],PARAMETER["standard_parallel_1",29.5],PARAMETER["standard_parallel_2",45.5],PARAMETER["latitude_of_center",23],PARAMETER["longitude_of_center",-96],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["Meter",1]]"#;
    assert_eq!(InputCrs::from_wkt(albers_prj), Some(InputCrs::EPSG_5070));

    let lcc_param_prj = r#"PROJCS["RGF93_Lambert_93",GEOGCS["GCS_RGF_1993",DATUM["D_RGF_1993",SPHEROID["GRS_1980",6378137,298.257222101]],PRIMEM["Greenwich",0],UNIT["Degree",0.017453292519943295]],PROJECTION["Lambert_Conformal_Conic"],PARAMETER["standard_parallel_1",44],PARAMETER["standard_parallel_2",49],PARAMETER["latitude_of_origin",46.5],PARAMETER["central_meridian",3],PARAMETER["false_easting",700000],PARAMETER["false_northing",6600000],UNIT["Meter",1]]"#;
    assert_eq!(InputCrs::from_wkt(lcc_param_prj), Some(InputCrs::EPSG_2154));

    let bng_prj = r#"PROJCS["British_National_Grid",GEOGCS["GCS_OSGB_1936",DATUM["D_OSGB_1936",SPHEROID["Airy_1830",6377563.396,299.3249646]],PRIMEM["Greenwich",0],UNIT["Degree",0.017453292519943295]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",49],PARAMETER["central_meridian",-2],PARAMETER["scale_factor",0.9996012717],PARAMETER["false_easting",400000],PARAMETER["false_northing",-100000],UNIT["Meter",1]]"#;
    assert_eq!(InputCrs::from_wkt(bng_prj), Some(InputCrs::EPSG_27700));

    let geog_prj = r#"GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["Degree",0.017453292519943295]]"#;
    assert_eq!(InputCrs::from_wkt(geog_prj), Some(InputCrs::Geographic));

    // PROJ4 strings
    assert_eq!(
        InputCrs::parse("+proj=utm +zone=31 +datum=WGS84 +units=m +no_defs"),
        Some(InputCrs::Utm {
            zone: 31,
            south: false
        })
    );
    assert_eq!(
        InputCrs::parse("+proj=utm +zone=56 +south +datum=WGS84 +units=m"),
        Some(InputCrs::Utm {
            zone: 56,
            south: true
        })
    );
    assert_eq!(
        InputCrs::parse(
            "+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 +nadgrids=@null +units=m +no_defs"
        ),
        Some(InputCrs::WebMercator)
    );
    assert_eq!(
        InputCrs::parse(
            "+proj=stere +lat_0=90 +lat_ts=70 +lon_0=-45 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
        ),
        Some(InputCrs::EPSG_3413)
    );
    // PROJ4 with non-zero false easting for polar stereo still returns None
    assert_eq!(
        InputCrs::parse(
            "+proj=stere +lat_0=90 +lat_ts=70 +lon_0=-45 +x_0=100000 +y_0=0 +datum=WGS84"
        ),
        None
    );
    // PROJ4 LCC / LAEA / Albers / Transverse Mercator now supported
    assert_eq!(
        InputCrs::parse(
            "+proj=lcc +lat_1=44 +lat_2=49 +lat_0=46.5 +lon_0=3 +x_0=700000 +y_0=6600000 +datum=WGS84 +units=m"
        ),
        Some(InputCrs::EPSG_2154)
    );
    assert_eq!(
        InputCrs::parse(
            "+proj=laea +lat_0=52 +lon_0=10 +x_0=4321000 +y_0=3210000 +datum=WGS84 +units=m"
        ),
        Some(InputCrs::EPSG_3035)
    );
    assert_eq!(
        InputCrs::parse(
            "+proj=aea +lat_0=23 +lon_0=-96 +lat_1=29.5 +lat_2=45.5 +x_0=0 +y_0=0 +datum=WGS84 +units=m"
        ),
        Some(InputCrs::EPSG_5070)
    );

    // Canonical roundtrip for all new CRS variants
    for crs in [
        InputCrs::EPSG_3035,
        InputCrs::EPSG_5070,
        InputCrs::EPSG_2154,
        InputCrs::EPSG_3347,
        InputCrs::EPSG_27700,
        InputCrs::LambertAzimuthalEqualArea {
            lon0: 20.0,
            lat0: 45.0,
            false_easting: 1_000_000.0,
            false_northing: 500_000.0,
        },
        InputCrs::AlbersEqualArea {
            lon0: -100.0,
            lat0: 40.0,
            lat1: 30.0,
            lat2: 50.0,
            false_easting: 100_000.0,
            false_northing: 200_000.0,
        },
        InputCrs::LambertConformalConic {
            lon0: -90.0,
            lat0: 40.0,
            lat1: 33.0,
            lat2: 45.0,
            k0: 1.0,
            false_easting: 0.0,
            false_northing: 0.0,
        },
        InputCrs::TransverseMercator {
            lon0: 15.0,
            lat0: 50.0,
            k0: 0.9996,
            false_easting: 500_000.0,
            false_northing: 0.0,
        },
    ] {
        let name = crs.canonical_name();
        assert_eq!(
            InputCrs::parse(&name),
            Some(crs),
            "canonical roundtrip failed for {name}"
        );
    }

    // Canonical roundtrip for custom Polar Stereographic
    let custom_ps = InputCrs::PolarStereographic {
        south: false,
        central_meridian: 10.0,
        standard_parallel: 60.0,
    };
    assert_eq!(
        InputCrs::parse(&custom_ps.canonical_name()),
        Some(custom_ps)
    );

    // Regression tests for Astra audit blockers #3, #4, and minor #1:
    // 1. Ellipsoidal Mercator (EPSG:3395) MUST NOT match spherical WebMercator (EPSG:3857)
    assert_eq!(InputCrs::parse("+proj=merc +datum=WGS84 +units=m"), None);
    // 2. Polar stereographic with scale factor k != 1 (UPS) MUST NOT drop k
    assert_eq!(
        InputCrs::parse("+proj=stere +lat_0=90 +lon_0=0 +k=0.994 +datum=WGS84"),
        None
    );
    // 3. Non-finite parameters MUST be rejected
    assert_eq!(
        InputCrs::parse("+proj=merc +a=6378137 +b=6378137 +lon_0=nan"),
        None
    );
    assert_eq!(InputCrs::parse("+proj=utm +zone=32 +x_0=NaN"), None);
    assert_eq!(InputCrs::parse("+proj=stere +lat_0=NaN +lat_ts=70"), None);
    assert_eq!(InputCrs::parse("+proj=utm +zone=32 +y_0=inf"), None);
    // 4. Rotated-pole WKT2 derived GEOGCRS MUST NOT silently match Geographic
    let rot_wkt2 = r#"GEOGCRS["undefined",BASEGEOGCRS["undefined",DATUM["WGS 84"]],DERIVINGCONVERSION["Pole rotation (netCDF CF convention)",METHOD["Pole rotation (netCDF CF convention)"]]]"#;
    assert_eq!(InputCrs::parse(rot_wkt2), None);
    // 5. Malformed EPSG codes with leading '+' or decimal suffix MUST be rejected
    assert_eq!(InputCrs::parse("EPSG:+4326"), None);
    assert_eq!(InputCrs::parse("EPSG:4326.1"), None);
}

#[test]
fn batch_transform_and_serde_roundtrip() {
    let crs = InputCrs::Utm {
        zone: 31,
        south: false,
    };
    let (xs, ys) = crs.transform_points_from_wgs84(&[2.294481, 3.0], &[48.858370, 45.0]);
    let (lons, lats) = crs.transform_points_to_wgs84(&xs, &ys);
    assert!((lons[0] - 2.294481).abs() < 1e-8);
    assert!((lats[0] - 48.858370).abs() < 1e-8);
    assert!((lons[1] - 3.0).abs() < 1e-8);
    assert!((lats[1] - 45.0).abs() < 1e-8);

    let json = serde_json::to_string(&crs).unwrap();
    let parsed: InputCrs = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed, crs);
}

#[test]
fn roundtrips_all_regional_projected_crs_variants() {
    let test_sets: &[(InputCrs, &[(f64, f64)])] = &[
        (
            InputCrs::EPSG_3035,
            &[(-9.14, 38.72), (10.0, 52.0), (24.94, 60.17), (12.50, 41.90)],
        ),
        (
            InputCrs::LambertAzimuthalEqualArea {
                lon0: 0.0,
                lat0: 90.0,
                false_easting: 0.0,
                false_northing: 0.0,
            },
            &[(0.0, 90.0), (45.0, 75.0), (-120.0, 60.0)],
        ),
        (
            InputCrs::LambertAzimuthalEqualArea {
                lon0: 0.0,
                lat0: -90.0,
                false_easting: 0.0,
                false_northing: 0.0,
            },
            &[(0.0, -90.0), (150.0, -70.0), (-60.0, -55.0)],
        ),
        (
            InputCrs::EPSG_5070,
            &[
                (-122.42, 37.77),
                (-96.0, 23.0),
                (-71.06, 42.36),
                (-80.19, 25.76),
            ],
        ),
        (
            // Southern hemisphere Albers (e.g. Australia)
            InputCrs::AlbersEqualArea {
                lon0: 132.0,
                lat0: 0.0,
                lat1: -18.0,
                lat2: -36.0,
                false_easting: 0.0,
                false_northing: 0.0,
            },
            &[(151.21, -33.86), (115.86, -31.95), (130.84, -12.46)],
        ),
        (
            InputCrs::EPSG_2154,
            &[(-4.49, 48.39), (3.0, 46.5), (7.75, 48.58), (5.37, 43.30)],
        ),
        (
            InputCrs::EPSG_3347,
            &[(-123.12, 49.28), (-91.87, 63.39), (-63.57, 44.65)],
        ),
        (
            // Southern hemisphere LCC
            InputCrs::LambertConformalConic {
                lon0: 145.0,
                lat0: -37.0,
                lat1: -36.0,
                lat2: -38.0,
                k0: 1.0,
                false_easting: 2_500_000.0,
                false_northing: 2_500_000.0,
            },
            &[(144.96, -37.81), (149.13, -35.28)],
        ),
        (
            InputCrs::EPSG_27700,
            &[(-5.0, 50.1), (-2.0, 49.0), (-3.19, 55.95), (1.30, 52.63)],
        ),
    ];

    for &(crs, pts) in test_sets {
        assert!(crs.is_valid(), "CRS {:?} should be valid", crs);
        for &(lon, lat) in pts {
            let (x, y) = crs
                .forward(lon, lat)
                .unwrap_or_else(|| panic!("forward failed for {crs:?} at ({lon}, {lat})"));
            let (rt_lon, rt_lat) = crs
                .inverse(x, y)
                .unwrap_or_else(|| panic!("inverse failed for {crs:?} at ({x}, {y})"));
            assert!(
                (rt_lat - lat).abs() < 1e-6,
                "lat roundtrip failed for {crs:?}: got {rt_lat}, expected {lat}"
            );
            if lat.abs() < 89.999 {
                assert!(
                    wrap_lon_180(rt_lon - lon).abs() < 1e-6,
                    "lon roundtrip failed for {crs:?}: got {rt_lon}, expected {lon}"
                );
            }
        }
    }
}

#[test]
fn climate_and_cryosphere_crs_match_authoritative_pyproj_references() {
    // Authoritative pyproj 3.7.1 WGS84 reference coordinates for EURO-CORDEX, GOES-16/18,
    // Meteosat SEVIRI, and NSIDC EASE-Grid 2.0 (EPSG:6931 / 6932 / 6933).
    let rot_cases: &[(&str, InputCrs, f64, f64, f64, f64)] = &[
        (
            "EURO-CORDEX Paris (nplon=0)",
            InputCrs::EURO_CORDEX,
            2.3522,
            48.8566,
            -10.223_074_620,
            -0.811_139_801,
        ),
        (
            "EURO-CORDEX Berlin (nplon=0)",
            InputCrs::EURO_CORDEX,
            13.4050,
            52.5200,
            -2.795_566_288,
            1.856_818_830,
        ),
        (
            "EURO-CORDEX Madrid (nplon=0)",
            InputCrs::EURO_CORDEX,
            -3.7038,
            40.4168,
            -16.514_373_575,
            -7.907_583_373,
        ),
        (
            "EURO-CORDEX North Pole (nplon=0)",
            InputCrs::EURO_CORDEX,
            0.0,
            90.0,
            0.0,
            39.25,
        ),
        (
            "EURO-CORDEX Paris (nplon=15)",
            InputCrs::RotatedPole {
                pole_lon_deg: -162.0,
                pole_lat_deg: 39.25,
                north_pole_lon_deg: 15.0,
            },
            2.3522,
            48.8566,
            4.776_925_380,
            -0.811_139_801,
        ),
    ];

    for &(name, crs, lon, lat, exp_rlon, exp_rlat) in rot_cases {
        let (rlon, rlat) = crs
            .forward(lon, lat)
            .unwrap_or_else(|| panic!("{name}: forward returned None"));
        assert!(
            wrap_lon_180(rlon - exp_rlon).abs() < 1e-6 && (rlat - exp_rlat).abs() < 1e-6,
            "{name}: got ({rlon:.9}, {rlat:.9}), expected ({exp_rlon:.9}, {exp_rlat:.9})"
        );
        let (rt_lon, rt_lat) = crs
            .inverse(rlon, rlat)
            .unwrap_or_else(|| panic!("{name}: inverse returned None"));
        assert!(
            (rt_lat - lat).abs() < 1e-8,
            "{name}: inverse lat error {:.3e}",
            (rt_lat - lat).abs()
        );
        if lat.abs() < 89.999 {
            assert!(
                wrap_lon_180(rt_lon - lon).abs() < 1e-8,
                "{name}: inverse lon error {:.3e}",
                wrap_lon_180(rt_lon - lon).abs()
            );
        }
    }

    let metric_cases: &[(&str, InputCrs, f64, f64, f64, f64)] = &[
        (
            "GOES-16 Sub-Satellite",
            InputCrs::GOES_EAST,
            -75.0,
            0.0,
            0.0,
            0.0,
        ),
        (
            "GOES-16 Miami",
            InputCrs::GOES_EAST,
            -80.19,
            25.76,
            -509_134.303_269,
            2_700_571.125_920,
        ),
        (
            "GOES-16 NYC",
            InputCrs::GOES_EAST,
            -74.006,
            40.7128,
            80_037.906_407,
            3_951_696.330_309,
        ),
        (
            "GOES-16 Bogota",
            InputCrs::GOES_EAST,
            -74.072,
            4.711,
            102_878.229_084,
            519_980.672_793,
        ),
        (
            "GOES-18 Hawaii",
            InputCrs::GOES_WEST,
            -155.5,
            19.6,
            -1_866_938.230_209,
            2_084_148.307_143,
        ),
        (
            "GOES-18 San Francisco",
            InputCrs::GOES_WEST,
            -122.42,
            37.77,
            1_212_850.799_718,
            3_716_315.284_943,
        ),
        (
            "Meteosat Sub-Satellite",
            InputCrs::METEOSAT_SEVIRI,
            0.0,
            0.0,
            0.0,
            0.0,
        ),
        (
            "Meteosat London",
            InputCrs::METEOSAT_SEVIRI,
            -0.127_758,
            51.507_351,
            -8_312.623_106,
            4_630_540.508_856,
        ),
        (
            "Meteosat Cape Town",
            InputCrs::METEOSAT_SEVIRI,
            18.4241,
            -33.9249,
            1_612_356.613_240,
            -3_396_999.548_825,
        ),
        (
            "Meteosat Cairo",
            InputCrs::METEOSAT_SEVIRI,
            31.2357,
            30.0444,
            2_733_584.191_242,
            3_018_412.778_573,
        ),
        (
            "EASE-Grid 2.0 North Pole (EPSG:6931)",
            InputCrs::from_epsg(6931).unwrap(),
            0.0,
            90.0,
            0.0,
            0.0,
        ),
        (
            "EASE-Grid 2.0 North Greenland (EPSG:6931)",
            InputCrs::from_epsg(6931).unwrap(),
            -38.46,
            72.58,
            -1_205_146.597_006,
            -1_517_249.916_808,
        ),
        (
            "EASE-Grid 2.0 North Tromso (EPSG:6931)",
            InputCrs::from_epsg(6931).unwrap(),
            18.955_324,
            69.649_205,
            734_182.776_063,
            -2_137_634.837_019,
        ),
        (
            "EASE-Grid 2.0 South Pole (EPSG:6932)",
            InputCrs::from_epsg(6932).unwrap(),
            0.0,
            -90.0,
            0.0,
            0.0,
        ),
        (
            "EASE-Grid 2.0 South McMurdo (EPSG:6932)",
            InputCrs::from_epsg(6932).unwrap(),
            166.6667,
            -77.8419,
            312_538.360_952,
            -1_318_706.455_240,
        ),
        (
            "EASE-Grid 2.0 Global Origin (EPSG:6933)",
            InputCrs::from_epsg(6933).unwrap(),
            0.0,
            0.0,
            0.0,
            0.0,
        ),
        (
            "EASE-Grid 2.0 Global NYC (EPSG:6933)",
            InputCrs::from_epsg(6933).unwrap(),
            -74.006,
            40.7128,
            -7_140_563.656_248,
            4_776_769.115_606,
        ),
        (
            "EASE-Grid 2.0 Global Brussels (EPSG:6933)",
            InputCrs::from_epsg(6933).unwrap(),
            4.3517,
            50.8503,
            419_879.345_768,
            5_683_710.696_561,
        ),
        (
            "EASE-Grid 2.0 Global Sydney (EPSG:6933)",
            InputCrs::from_epsg(6933).unwrap(),
            151.215_297,
            -33.856_784,
            14_590_201.524_565,
            -4_077_862.482_877,
        ),
        (
            "EASE-Grid 2.0 Global 30N (EPSG:6933)",
            InputCrs::from_epsg(6933).unwrap(),
            10.0,
            30.0,
            964_862.802_509,
            3_658_789.324_855,
        ),
    ];

    for &(name, crs, lon, lat, exp_x, exp_y) in metric_cases {
        let (x, y) = crs
            .forward(lon, lat)
            .unwrap_or_else(|| panic!("{name}: forward returned None"));
        let err_m = (x - exp_x).hypot(y - exp_y);
        assert!(
            err_m < 1e-3,
            "{name}: forward error {err_m:.6} m >= 1 mm (got ({x:.6}, {y:.6}), expected ({exp_x:.6}, {exp_y:.6}))"
        );
        let (rt_lon, rt_lat) = crs
            .inverse(x, y)
            .unwrap_or_else(|| panic!("{name}: inverse returned None"));
        assert!(
            (rt_lat - lat).abs() < 1e-6,
            "{name}: inverse lat error {:.3e} deg",
            (rt_lat - lat).abs()
        );
        if lat.abs() < 89.999 {
            assert!(
                wrap_lon_180(rt_lon - lon).abs() < 1e-6,
                "{name}: inverse lon error {:.3e} deg",
                wrap_lon_180(rt_lon - lon).abs()
            );
        }
    }

    // Geostationary far-hemisphere & off-limb rejection checks
    assert!(InputCrs::GOES_EAST.forward(105.0, 0.0).is_none());
    assert!(InputCrs::METEOSAT_SEVIRI.forward(180.0, 0.0).is_none());
    assert!(
        InputCrs::GOES_EAST
            .inverse(6_500_000.0, 6_500_000.0)
            .is_none()
    );
    assert!(
        InputCrs::METEOSAT_SEVIRI
            .inverse(7_000_000.0, 0.0)
            .is_none()
    );

    // EASE-Grid 2.0 Global out-of-domain rejection
    assert!(
        InputCrs::EaseGrid2Global
            .inverse(0.0, 9_000_000.0)
            .is_none()
    );
    assert!(
        InputCrs::EaseGrid2Global
            .inverse(20_000_000.0, 0.0)
            .is_none()
    );
}

#[test]
fn parses_cf_grid_mapping_wkt_proj4_and_epsg_for_climate_cryosphere() {
    use serde_json::json;

    // EPSG & canonical roundtrip
    assert_eq!(InputCrs::from_epsg(6931), Some(InputCrs::EaseGrid2North));
    assert_eq!(InputCrs::from_epsg(6932), Some(InputCrs::EaseGrid2South));
    assert_eq!(InputCrs::from_epsg(6933), Some(InputCrs::EaseGrid2Global));
    assert_eq!(InputCrs::parse("EPSG:6931"), Some(InputCrs::EaseGrid2North));
    assert_eq!(InputCrs::parse("EPSG:6932"), Some(InputCrs::EaseGrid2South));
    assert_eq!(
        InputCrs::parse("EPSG:6933"),
        Some(InputCrs::EaseGrid2Global)
    );
    assert_eq!(InputCrs::parse("euro_cordex"), Some(InputCrs::EURO_CORDEX));

    for crs in [
        InputCrs::EURO_CORDEX,
        InputCrs::RotatedPole {
            pole_lon_deg: -162.0,
            pole_lat_deg: 39.25,
            north_pole_lon_deg: 15.0,
        },
        InputCrs::GOES_EAST,
        InputCrs::GOES_WEST,
        InputCrs::METEOSAT_SEVIRI,
        InputCrs::EaseGrid2North,
        InputCrs::EaseGrid2South,
        InputCrs::EaseGrid2Global,
    ] {
        assert!(crs.is_valid());
        let name = crs.canonical_name();
        assert_eq!(
            InputCrs::parse(&name),
            Some(crs),
            "canonical roundtrip failed for {name}"
        );
    }

    // PROJ4 strings
    assert_eq!(
        InputCrs::parse(
            "+proj=ob_tran +o_proj=longlat +o_lon_p=0 +o_lat_p=39.25 +lon_0=18 +datum=WGS84 +no_defs"
        ),
        Some(InputCrs::EURO_CORDEX)
    );
    assert_eq!(
        InputCrs::parse(
            "+proj=geos +sweep=x +lon_0=-75 +h=35786023 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs"
        ),
        Some(InputCrs::GOES_EAST)
    );
    assert_eq!(
        InputCrs::parse(
            "+proj=geos +lon_0=0 +h=35785831 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs"
        ),
        Some(InputCrs::METEOSAT_SEVIRI)
    );
    assert_eq!(
        InputCrs::parse("+proj=cea +lat_ts=30 +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m"),
        Some(InputCrs::EaseGrid2Global)
    );

    // WKT1 / WKT2 strings (real pyproj-formatted definitions)
    let rot_wkt2_full = r#"GEOGCRS["undefined",BASEGEOGCRS["undefined",DATUM["World Geodetic System 1984"]],DERIVINGCONVERSION["Pole rotation (netCDF CF convention)",METHOD["Pole rotation (netCDF CF convention)"],PARAMETER["Grid north pole latitude (netCDF CF convention)",39.25],PARAMETER["Grid north pole longitude (netCDF CF convention)",-162],PARAMETER["North pole grid longitude (netCDF CF convention)",15]]]"#;
    assert_eq!(
        InputCrs::from_wkt(rot_wkt2_full),
        Some(InputCrs::RotatedPole {
            pole_lon_deg: -162.0,
            pole_lat_deg: 39.25,
            north_pole_lon_deg: 15.0,
        })
    );

    let goes_wkt2 = r#"PROJCRS["undefined",BASEGEOGCRS["WGS 84",DATUM["World Geodetic System 1984"]],CONVERSION["unknown",METHOD["Geostationary Satellite (Sweep X)"],PARAMETER["Satellite height",35786023],PARAMETER["Latitude of natural origin",0],PARAMETER["Longitude of natural origin",-75],PARAMETER["False easting",0],PARAMETER["False northing",0]],CS[Cartesian,2]]"#;
    assert_eq!(InputCrs::from_wkt(goes_wkt2), Some(InputCrs::GOES_EAST));

    let meteosat_wkt1 = r#"PROJCS["undefined",GEOGCS["undefined",DATUM["undefined",SPHEROID["undefined",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["satellite_height",35785831],PARAMETER["Latitude of natural origin",0],PARAMETER["central_meridian",0],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1]]"#;
    assert_eq!(
        InputCrs::from_wkt(meteosat_wkt1),
        Some(InputCrs::METEOSAT_SEVIRI)
    );

    let ease_global_wkt = r#"PROJCS["WGS 84 / NSIDC EASE-Grid 2.0 Global",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]]],PROJECTION["Cylindrical_Equal_Area"],PARAMETER["standard_parallel_1",30],PARAMETER["central_meridian",0],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1]]"#;
    assert_eq!(
        InputCrs::from_wkt(ease_global_wkt),
        Some(InputCrs::EaseGrid2Global)
    );

    // CF-Convention grid_mapping dicts: all 9 required mappings + lambert_cylindrical_equal_area
    assert_eq!(
        InputCrs::from_cf_grid_mapping(&json!({
            "grid_mapping_name": "rotated_latitude_longitude",
            "grid_north_pole_longitude": -162.0,
            "grid_north_pole_latitude": 39.25
        })),
        Some(InputCrs::EURO_CORDEX)
    );
    assert_eq!(
        InputCrs::from_cf_grid_mapping(&json!({
            "grid_mapping_name": "geostationary",
            "longitude_of_projection_origin": -75.0,
            "perspective_point_height": 35_786_023.0,
            "sweep_angle_axis": "x"
        })),
        Some(InputCrs::GOES_EAST)
    );
    assert_eq!(
        InputCrs::from_cf_grid_mapping(&json!({
            "grid_mapping_name": "geostationary",
            "longitude_of_projection_origin": 0.0,
            "perspective_point_height": 35_785_831.0,
            "sweep_angle_axis": "y"
        })),
        Some(InputCrs::METEOSAT_SEVIRI)
    );
    assert_eq!(
        InputCrs::from_cf_grid_mapping(&json!({
            "grid_mapping_name": "lambert_azimuthal_equal_area",
            "longitude_of_projection_origin": 10.0,
            "latitude_of_projection_origin": 52.0,
            "false_easting": 4_321_000.0,
            "false_northing": 3_210_000.0
        })),
        Some(InputCrs::EPSG_3035)
    );
    assert_eq!(
        InputCrs::from_cf_grid_mapping(&json!({
            "grid_mapping_name": "lambert_cylindrical_equal_area",
            "longitude_of_central_meridian": 0.0,
            "standard_parallel": 30.0
        })),
        Some(InputCrs::EaseGrid2Global)
    );
    assert_eq!(
        InputCrs::from_cf_grid_mapping(&json!({
            "grid_mapping_name": "albers_conical_equal_area",
            "standard_parallel": [29.5, 45.5],
            "longitude_of_central_meridian": -96.0,
            "latitude_of_projection_origin": 23.0
        })),
        Some(InputCrs::EPSG_5070)
    );
    assert_eq!(
        InputCrs::from_cf_grid_mapping(&json!({
            "grid_mapping_name": "lambert_conformal_conic",
            "standard_parallel": [44.0, 49.0],
            "longitude_of_central_meridian": 3.0,
            "latitude_of_projection_origin": 46.5,
            "false_easting": 700_000.0,
            "false_northing": 6_600_000.0
        })),
        Some(InputCrs::EPSG_2154)
    );
    assert_eq!(
        InputCrs::from_cf_grid_mapping(&json!({
            "grid_mapping_name": "transverse_mercator",
            "longitude_of_central_meridian": -2.0,
            "latitude_of_projection_origin": 49.0,
            "scale_factor_at_central_meridian": 0.999_601_271_7,
            "false_easting": 400_000.0,
            "false_northing": -100_000.0
        })),
        Some(InputCrs::EPSG_27700)
    );
    assert_eq!(
        InputCrs::from_cf_grid_mapping(&json!({
            "grid_mapping_name": "polar_stereographic",
            "straight_vertical_longitude_from_pole": -45.0,
            "latitude_of_projection_origin": 90.0,
            "standard_parallel": 70.0
        })),
        Some(InputCrs::EPSG_3413)
    );
    assert_eq!(
        InputCrs::from_cf_grid_mapping(&json!({
            "grid_mapping_name": "mercator",
            "longitude_of_projection_origin": 0.0,
            "standard_parallel": 0.0
        })),
        Some(InputCrs::WebMercator)
    );
    assert_eq!(
        InputCrs::from_cf_grid_mapping(&json!({
            "grid_mapping_name": "latitude_longitude"
        })),
        Some(InputCrs::Geographic)
    );
    // Reject unknown / incomplete / ellipsoidal-mercator CF dicts cleanly
    assert_eq!(
        InputCrs::from_cf_grid_mapping(&json!({
            "grid_mapping_name": "rotated_latitude_longitude"
        })),
        None
    );
    assert_eq!(
        InputCrs::from_cf_grid_mapping(&json!({
            "grid_mapping_name": "mercator",
            "inverse_flattening": 298.257_223_563
        })),
        None
    );
    assert_eq!(
        InputCrs::from_cf_grid_mapping(&json!({
            "grid_mapping_name": "vertical_perspective"
        })),
        None
    );
}
