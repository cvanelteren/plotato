use plotato_geo::crs::InputCrs;
use plotato_geo::hillshade::{
    BlendMode, DirectionalLight, LightSource, blend_rgba, compute_hillshade, horn_gradient,
};
use plotato_geo::natural_earth::{
    NaturalEarthLayer, NaturalEarthResolution, default_natural_earth_cache_dir,
    load_natural_earth_countries, load_natural_earth_lines, natural_earth_cache_path,
    store_natural_earth_cache,
};
use plotato_geo::projections::{
    GeoLabelSides, GeoProjection, format_geo_tick_label, geo_tick_labels_with_options,
    graticule_lines_shifted, minor_graticule_lines_with_explicit, resolve_effective_lat_sides,
    resolve_effective_lon_sides,
};
use plotato_geo::{
    GeoRasterExtent, GeoTiffData, add_cyclic_1d, add_cyclic_2d, encode_geotiff_f32_bytes,
    is_open_cyclic_lon, normalize_lon_180, normalize_lon_360, normalize_lon_relative,
    parse_geo_features_auto, parse_topojson_features, prepare_geo_grid_1d,
    prepare_geo_quadmesh_strips, read_geotiff_bytes, read_geotiff_multiband_bytes,
    topojson_object_names, topojson_to_geojson, try_extract_rectilinear_1d,
};

#[test]
fn crs_wkt_and_epsg_parsing_plus_hillshade_blends_and_gradients() {
    let crs_specs = [
        "EPSG:4326",
        "EPSG:3857",
        "EPSG:32632",
        "EPSG:32718",
        "EPSG:3035",
        "+proj=longlat +datum=WGS84",
        "+proj=utm +zone=33 +datum=WGS84",
        r#"GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]"#,
        r#"PROJCS["WGS 84 / UTM zone 32N",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",9],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",0],UNIT["metre",1]]"#,
        r#"PROJCS["Lambert",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]]],PROJECTION["Lambert_Conformal_Conic_2SP"],PARAMETER["standard_parallel_1",30],PARAMETER["standard_parallel_2",60],PARAMETER["latitude_of_origin",45],PARAMETER["central_meridian",-96],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1]]"#,
        r#"PROJCS["Albers",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]]],PROJECTION["Albers_Conic_Equal_Area"],PARAMETER["standard_parallel_1",29.5],PARAMETER["standard_parallel_2",45.5],PARAMETER["latitude_of_origin",37.5],PARAMETER["central_meridian",-96],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1]]"#,
    ];
    for spec in crs_specs {
        let crs = InputCrs::parse(spec).unwrap_or_else(|| panic!("failed parsing {spec}"));
        let (lons, lats) = crs.transform_points_to_wgs84(&[500_000.0], &[4_500_000.0]);
        assert_eq!((lons.len(), lats.len()), (1, 1));
        let (xs, ys) = crs.transform_points_from_wgs84(&[9.0], &[45.0]);
        assert_eq!((xs.len(), ys.len()), (1, 1));
    }
    assert!(InputCrs::parse("INVALID_CRS_XYZ").is_none());

    // Hillshade gradients, multi-directional illumination, and all BlendModes.
    let nrows = 6usize;
    let ncols = 6usize;
    let mut dem = Vec::with_capacity(nrows * ncols);
    for r in 0..nrows {
        for c in 0..ncols {
            let dx = c as f64 - 2.5;
            let dy = r as f64 - 2.5;
            dem.push(1000.0 * (-(dx * dx + dy * dy) * 0.25).exp());
        }
    }
    let grad = horn_gradient(&dem, nrows, ncols, 100.0, 100.0, false).unwrap();
    assert_eq!(grad.dz_dx.len(), nrows * ncols);

    let ls = LightSource {
        lights: Some(vec![
            DirectionalLight::new(315.0, 45.0, 0.7),
            DirectionalLight::new(45.0, 35.0, 0.3),
        ]),
        ..LightSource::default()
    };
    let hs = compute_hillshade(&dem, nrows, ncols, &ls, 2.0, 100.0, 100.0, false).unwrap();
    assert_eq!(hs.len(), nrows * ncols);
    assert!(hs.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));

    let base_rgba: Vec<u8> = (0..nrows * ncols)
        .flat_map(|_| [120u8, 160u8, 90u8, 255u8])
        .collect();
    for mode in [
        BlendMode::Overlay,
        BlendMode::Soft,
        BlendMode::Multiply,
        BlendMode::Hsv,
    ] {
        assert_eq!(BlendMode::from_name(mode.as_str()), Some(mode));
        let out = blend_rgba(&base_rgba, &hs, nrows, ncols, mode, 0.8, &ls).unwrap();
        assert_eq!(out.len(), base_rgba.len());
    }
}

#[test]
fn cyclic_longitude_wrapping_geo_tick_labels_and_topojson() {
    assert!((normalize_lon_180(190.0) - (-170.0)).abs() < 1e-9);
    assert!((normalize_lon_360(-30.0) - 330.0).abs() < 1e-9);
    assert!((normalize_lon_relative(170.0, -170.0) - (-20.0)).abs() < 1e-9);

    let lons = vec![0.0, 90.0, 180.0, 270.0];
    assert!(is_open_cyclic_lon(&lons));
    let (cvals, clons) = add_cyclic_1d(&[1.0, 2.0, 3.0, 4.0], &lons).unwrap();
    assert_eq!(clons.len(), 5);
    assert_eq!(cvals[4], 1.0);

    let (cgrid, clons2, new_ncols) =
        add_cyclic_2d(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 2, 4, &lons).unwrap();
    assert_eq!(clons2.len(), 5);
    assert_eq!(new_ncols, 5);
    assert_eq!(cgrid.len(), 10);

    let lats = vec![-30.0, 30.0];
    let bands = prepare_geo_grid_1d(
        &lons,
        &lats,
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        2,
        4,
        GeoProjection::Robinson,
        0.0,
    );
    assert!(!bands.is_empty());

    let strips =
        prepare_geo_quadmesh_strips(&[0.0, 120.0, 240.0, 360.0], 3, GeoProjection::Robinson, 0.0);
    assert!(!strips.is_empty());

    let rect = try_extract_rectilinear_1d(
        &[0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        2,
        3,
    );
    assert!(rect.is_some());

    // Graticules and geo tick labels across DMS/decimal, projections, and side overrides.
    assert!(format_geo_tick_label(45.5, true, true).contains('E'));
    assert!(format_geo_tick_label(-30.25, false, true).contains('S'));
    assert!(format_geo_tick_label(0.0, true, false).contains('0'));

    for proj in [
        GeoProjection::Robinson,
        GeoProjection::PlateCarree,
        GeoProjection::Mercator,
        GeoProjection::NorthPolarStereo { center_lon: 0.0 },
        GeoProjection::LambertConformal {
            center_lon: -96.0,
            center_lat: 39.0,
            std_parallels: (33.0, 45.0),
        },
    ] {
        let grat = graticule_lines_shifted(proj, 0.0, 60.0, 30.0, None, None, None);
        assert!(!grat.is_empty());
        let minor = minor_graticule_lines_with_explicit(
            proj, 0.0, 60.0, 30.0, None, None, None, None, None,
        );
        assert!(!minor.is_empty());
        let _lon_sides = resolve_effective_lon_sides(
            proj,
            None,
            None,
            true,
            true,
            Some(true),
            Some(GeoLabelSides::ALL),
        );
        let _lat_sides = resolve_effective_lat_sides(true, Some(true), Some(GeoLabelSides::LEFT));
        let labels = geo_tick_labels_with_options(
            proj, 0.0, 60.0, 30.0, None, None, None, None, None, true, true,
        );
        assert!(labels.iter().all(|l| l.side <= 3 && !l.label.is_empty()));
    }

    // TopoJSON decoding (Point, LineString, Polygon, quantized transform).
    let topo = r#"{
        "type": "Topology",
        "transform": {"scale": [1.0, 1.0], "translate": [0.0, 0.0]},
        "arcs": [
            [[0, 0], [10, 0], [0, 10], [-10, 0], [0, -10]],
            [[20, 0], [5, 5], [5, -5]]
        ],
        "objects": {
            "regions": {
                "type": "GeometryCollection",
                "geometries": [
                    {"type": "Polygon", "arcs": [[0]], "properties": {"id": "box"}},
                    {"type": "LineString", "arcs": [1], "properties": {"id": "line"}},
                    {"type": "Point", "coordinates": [5, 5], "properties": {"id": "pt"}}
                ]
            }
        }
    }"#;
    let obj_names = topojson_object_names(topo).unwrap();
    assert_eq!(obj_names, vec!["regions"]);
    let gj = topojson_to_geojson(topo, Some("regions")).unwrap();
    assert!(gj.contains("FeatureCollection"));
    let feats = parse_topojson_features(topo, None).unwrap();
    assert_eq!(feats.len(), 3);
    let auto_feats = parse_geo_features_auto(topo, None).unwrap();
    assert_eq!(auto_feats.len(), 3);
}

#[test]
fn geotiff_roundtrip_and_natural_earth_cache_roundtrip() {
    let vals: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let extent = GeoRasterExtent::new(-10.0, 20.0, -5.0, 15.0);
    for deflate in [false, true] {
        let tiff =
            encode_geotiff_f32_bytes(&vals, 3, 2, extent, 4326, Some(-9999.0), deflate).unwrap();
        let decoded = read_geotiff_bytes(&tiff, None).unwrap();
        assert_eq!((decoded.height, decoded.width), (2, 3));
        match decoded.data {
            GeoTiffData::Scalar(ref v) => {
                assert!((v[0] - 1.0).abs() < 1e-5);
                assert!((v[5] - 6.0).abs() < 1e-5);
            }
            GeoTiffData::Rgba(_) => panic!("expected scalar GeoTiffData"),
        }
        let multi = read_geotiff_multiband_bytes(&tiff).unwrap();
        assert_eq!(multi.bands.len(), 1);
    }
    assert!(read_geotiff_bytes(b"not a tiff", None).is_err());

    struct ScopedTempDir(std::path::PathBuf);
    impl Drop for ScopedTempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let tmp_guard = ScopedTempDir(
        std::env::temp_dir().join(format!("plotato_ne_cache_{}", std::process::id())),
    );
    let _ = std::fs::remove_dir_all(&tmp_guard.0);
    let tmp = &tmp_guard.0;
    let _default_dir = default_natural_earth_cache_dir();
    let path = natural_earth_cache_path(
        NaturalEarthResolution::Res110m,
        NaturalEarthLayer::Coastlines,
        Some(tmp),
    );
    assert!(path.to_string_lossy().contains("110m"));

    let lines_gj = r#"{
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {},
            "geometry": {"type": "LineString", "coordinates": [[-10.0, 0.0], [10.0, 20.0]]}
        }]
    }"#;
    store_natural_earth_cache(
        NaturalEarthResolution::Res50m,
        NaturalEarthLayer::Coastlines,
        lines_gj,
        Some(tmp),
    )
    .unwrap();
    let loaded_lines = load_natural_earth_lines(
        NaturalEarthResolution::Res50m,
        NaturalEarthLayer::Coastlines,
        Some(tmp),
    )
    .unwrap();
    assert!(!loaded_lines.lines.is_empty());

    let countries_gj = r#"{
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "properties": {"NAME": "Testland", "ISO_A3": "TST"},
            "geometry": {"type": "Polygon", "coordinates": [[[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, 5.0], [0.0, 0.0]]]}
        }]
    }"#;
    store_natural_earth_cache(
        NaturalEarthResolution::Res50m,
        NaturalEarthLayer::Countries,
        countries_gj,
        Some(tmp),
    )
    .unwrap();
    let loaded_c = load_natural_earth_countries(NaturalEarthResolution::Res50m, Some(tmp)).unwrap();
    assert_eq!(loaded_c.countries.len(), 1);
}
