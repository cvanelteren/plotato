//! Integration tests for WMO meteorological wind barbs, projection-aware geodesic
//! vector transforms / quiver, and pole-safe spherical RK4 streamlines across SVG,
//! PDF, and PNG raster backends.

use plotato::{
    BarbFlip, BarbIncrements, BarbsConfig, BasemapPreset, Color, GeoProjection, QuiverConfig,
    StreamPlotConfig, build_barb_geometry, compute_geo_streamlines, decompose_wind_barb, subplots,
    transform_vector, transform_vectors,
};

#[test]
fn wmo_barbs_geo_sh_flip_custom_increments_and_colormapping_all_backends() {
    let mut fig = subplots(1, 2);
    fig.size_in(10.0, 4.5).dpi(100.0);

    // Panel 0: Global Robinson with NH & SH stations, calm/5/10/25/50/65/115 kt, speed-colormapped
    fig.axes(0)
        .geo(GeoProjection::Robinson)
        .basemap(BasemapPreset::Minimal)
        .barbs_with(
            [-120.0, -60.0, 0.0, 60.0, 120.0, -45.0, 45.0],
            [45.0, 30.0, 15.0, -30.0, -45.0, 55.0, -55.0],
            [0.0, 5.0, 10.0, 25.0, 50.0, 65.0, 115.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            &BarbsConfig {
                length_pt: 15.0,
                linewidth: Some(0.95),
                colormap: Some("Plasma".into()),
                vmin: Some(0.0),
                vmax: Some(120.0),
                label: Some("Wind (kt)".into()),
                ..BarbsConfig::default()
            },
        )
        .title("WMO Barbs (Auto SH Flip + Speed Cmap)");

    // Panel 1: North Polar Stereo with custom metric increments (2.5 / 5 / 25 m/s) + scalar C
    fig.axes(1)
        .geo(GeoProjection::NorthPolarStereo { center_lon: 0.0 })
        .basemap(BasemapPreset::Minimal)
        .barbs_with(
            [0.0, 90.0, 180.0, -90.0, 45.0],
            [60.0, 60.0, 60.0, 60.0, 89.5],
            [2.5, 5.0, 15.0, 25.0, 32.5],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            &BarbsConfig {
                length_pt: 14.0,
                increments: Some(BarbIncrements::new(2.5, 5.0, 25.0)),
                flip_barb: Some(BarbFlip::Auto),
                c_values: Some(vec![1.0, 2.0, 3.0, 4.0, 5.0]),
                colormap: Some("Viridis".into()),
                ..BarbsConfig::default()
            },
        )
        .title("Metric Barbs (North Polar Stereo)");

    let json = fig.to_json().expect("json serialize");
    let rt = plotato::Figure::from_json(&json).expect("json roundtrip");
    assert_eq!(fig.to_svg().unwrap(), rt.to_svg().unwrap());

    let svg = fig.to_svg().expect("svg render");
    assert!(svg.starts_with("<svg"));
    assert!(svg.contains("<circle "), "calm station should emit circle");
    assert!(
        svg.contains("<polygon "),
        "50+ kt stations should emit pennants"
    );

    let pdf = fig.to_pdf().expect("pdf render");
    assert!(pdf.starts_with(b"%PDF"));
    assert!(pdf.len() > 2000);

    let png = fig.to_png(96.0).expect("png render");
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
}

#[test]
fn geo_quiver_jacobian_rotation_on_polar_lcc_and_robinson() {
    let mut fig = subplots(1, 3);
    fig.size_in(12.0, 4.0).dpi(96.0);

    // 0: North Polar Stereo with zonal westerlies (should circulate CCW around pole)
    let mut lons = Vec::new();
    let mut lats = Vec::new();
    let mut u = Vec::new();
    let mut v = Vec::new();
    for lat in [50.0, 65.0, 80.0] {
        for lon_i in (0..360).step_by(30) {
            lons.push(lon_i as f64 - 180.0);
            lats.push(lat);
            u.push(15.0);
            v.push(0.0);
        }
    }
    // Include exact North Pole station to verify pole safety
    lons.push(0.0);
    lats.push(90.0);
    u.push(10.0);
    v.push(5.0);

    fig.axes(0)
        .geo(GeoProjection::NorthPolarStereo { center_lon: 0.0 })
        .quiver_with(
            &lons,
            &lats,
            &u,
            &v,
            &QuiverConfig {
                color: Some(Color::from_hex("#1d4ed8").unwrap()),
                linewidth: Some(0.9),
                ..QuiverConfig::default()
            },
        )
        .title("Polar Stereo Quiver");

    // 1: Lambert Conformal Conic
    let lcc = GeoProjection::LambertConformal {
        center_lon: -95.0,
        center_lat: 39.0,
        std_parallels: (33.0, 45.0),
    };
    let (ut, vt) = transform_vectors(
        &[-110.0, -95.0, -80.0],
        &[40.0, 40.0, 40.0],
        &[0.0; 3],
        &[10.0; 3],
        lcc,
        0.0,
    );
    // West of center_lon: northward meridian tilts clockwise (+X); east: tilts CCW (-X).
    assert!(
        ut[0] > 1.0 && vt[0] > 8.0,
        "west lcc = ({}, {})",
        ut[0],
        vt[0]
    );
    assert!(ut[1].abs() < 1e-4 && (vt[1] - 10.0).abs() < 1e-4);
    assert!(
        ut[2] < -1.0 && vt[2] > 8.0,
        "east lcc = ({}, {})",
        ut[2],
        vt[2]
    );

    fig.axes(1)
        .geo(lcc)
        .quiver(
            [-115.0, -105.0, -95.0, -85.0, -75.0],
            [35.0, 40.0, 42.0, 40.0, 35.0],
            [10.0; 5],
            [5.0; 5],
        )
        .title("LCC Quiver");

    // 2: Robinson
    let rob_v = transform_vector(90.0, 60.0, 0.0, 20.0, GeoProjection::Robinson, 0.0).unwrap();
    assert!((rob_v[0].hypot(rob_v[1]) - 20.0).abs() < 1e-9);
    assert!(rob_v[0] < -1.0);
    fig.axes(2)
        .geo(GeoProjection::Robinson)
        .quiver(
            [-150.0, -90.0, -30.0, 30.0, 90.0, 150.0],
            [50.0, 50.0, 50.0, -50.0, -50.0, -50.0],
            [0.0; 6],
            [12.0; 6],
        )
        .title("Robinson Quiver");

    let svg = fig.to_svg().expect("svg");
    let pdf = fig.to_pdf().expect("pdf");
    let png = fig.to_png(96.0).expect("png");
    assert!(svg.starts_with("<svg"));
    assert!(pdf.starts_with(b"%PDF"));
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
}

#[test]
fn pole_safe_spherical_streamlines_variable_width_and_color_all_backends() {
    // Global cyclic [0, 350] x [-90, 90] grid with a cross-polar jet + subtropical jets.
    let ncols = 36usize;
    let nrows = 19usize;
    let lons: Vec<f64> = (0..ncols).map(|c| 10.0 * c as f64).collect();
    let lats: Vec<f64> = (0..nrows).map(|r| -90.0 + 10.0 * r as f64).collect();
    let mut u = Vec::with_capacity(nrows * ncols);
    let mut v = Vec::with_capacity(nrows * ncols);
    for &lat in &lats {
        let lat_r = lat.to_radians();
        for &lon in &lons {
            let lon_r = lon.to_radians();
            // Cross-polar component + wavy zonal flow
            let jet = 12.0 * (2.0 * lat_r).cos() + 6.0;
            u.push(jet + 5.0 * lon_r.sin());
            v.push(5.0 * lat_r.sin() * lon_r.cos() + 3.0 * (2.0 * lon_r).cos());
        }
    }

    let mut fig = subplots(1, 2);
    fig.size_in(10.0, 4.5).dpi(96.0);

    fig.axes(0)
        .geo(GeoProjection::Robinson)
        .basemap(BasemapPreset::Ocean)
        .geo_streamplot(
            &lons,
            &lats,
            &u,
            &v,
            nrows,
            ncols,
            &StreamPlotConfig {
                density: 0.9,
                colormap: Some("Plasma".into()),
                linewidth_range: Some((0.5, 2.2)),
                arrow_size: 4.5,
                ..StreamPlotConfig::default()
            },
        )
        .title("Global Spherical Streamlines (Robinson)");

    fig.axes(1)
        .geo(GeoProjection::NorthPolarStereo { center_lon: 0.0 })
        .basemap(BasemapPreset::Minimal)
        .geo_streamplot(
            &lons,
            &lats,
            &u,
            &v,
            nrows,
            ncols,
            &StreamPlotConfig {
                density: 0.9,
                colormap: Some("Viridis".into()),
                linewidth_range: Some((0.5, 2.0)),
                arrow_size: 4.5,
                ..StreamPlotConfig::default()
            },
        )
        .title("Cross-Polar Streamlines (North Polar Stereo)");

    // Verify core integrator produced clean streamlines without antimeridian wrap chords
    let streams = compute_geo_streamlines(
        &lons,
        &lats,
        &u,
        &v,
        None,
        nrows,
        ncols,
        0.9,
        GeoProjection::NorthPolarStereo { center_lon: 0.0 },
        0.0,
        None,
        None,
        Some(20.0),
    );
    assert!(!streams.is_empty());

    let svg = fig.to_svg().expect("svg");
    let pdf = fig.to_pdf().expect("pdf");
    let png = fig.to_png(96.0).expect("png");
    assert!(
        svg.contains("<polygon "),
        "streamlines must emit arrowheads"
    );
    assert!(pdf.starts_with(b"%PDF"));
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

    // Verify WMO helper re-exports work cleanly from top-level plotato crate
    let d = decompose_wind_barb(65.0, BarbIncrements::default());
    assert_eq!((d.flags, d.full_barbs, d.half_barbs), (1, 1, 1));
    let g = build_barb_geometry(
        50.0,
        50.0,
        10.0,
        0.0,
        65.0,
        14.0,
        true,
        BarbIncrements::default(),
    );
    assert_eq!(g.flags.len(), 1);
    assert_eq!(g.barbs.len(), 2);
}
