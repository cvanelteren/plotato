use super::*;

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
