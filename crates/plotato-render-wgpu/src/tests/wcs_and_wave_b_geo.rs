use super::*;

#[test]
fn wcs_overlays_beam_scalebar_and_new_geo_projections_render() {
    use plotato_core::GeoProjection;
    use plotato_geo::{WcsBeamSpec, WcsOverlaySpec, WcsProjection, WcsScalebarSpec, WcsSpec};

    let mut fig = FigureSpec::subplots(1, 3);
    let mut wcs = WcsSpec {
        projection: WcsProjection::Tan,
        crpix: [32.0, 32.0],
        crval: [180.0, 30.0],
        cd: [[-0.02, 0.0], [0.0, 0.02]],
        grid_linestyle: ":".to_string(),
        grid_linewidth: 0.9,
        ..Default::default()
    };
    wcs.overlays.push(WcsOverlaySpec {
        frame: "GALACTIC".to_string(),
        show_grid: true,
        grid_color_hex: None,
        grid_alpha: 0.7,
        grid_linestyle: "-.".to_string(),
        grid_linewidth: 0.7,
        spacing_lon_deg: None,
        spacing_lat_deg: None,
        formatter_lon: Default::default(),
        formatter_lat: Default::default(),
        show_top_ticks: true,
        show_right_ticks: true,
        label_lon: Some("l".to_string()),
        label_lat: Some("b".to_string()),
    });
    wcs.beam = Some(WcsBeamSpec {
        major_deg: 0.25,
        minor_deg: 0.12,
        pa_deg: 35.0,
        corner: "bottom left".to_string(),
        facecolor_hex: None,
        edgecolor_hex: None,
        frame: true,
        pad_frac: 0.06,
    });
    wcs.scalebar = Some(WcsScalebarSpec {
        length_deg: 0.5,
        label: None,
        corner: "bottom right".to_string(),
        color_hex: None,
        linewidth: 2.0,
        frame: true,
        pad_frac: 0.06,
    });

    fig.axes[0].projection = AxesProjection::Wcs(wcs);
    fig.axes[0].add_series(SeriesSpec::Image {
        data: vec![0.5; 64 * 64],
        nrows: 64,
        ncols: 64,
        extent: Some([0.0, 64.0, 0.0, 64.0]),
        colormap: "Fire".to_string(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        origin_lower: true,
        interpolation: plotato_core::Interpolation::Bilinear,
        alpha: 1.0,
        label: None,
        zorder: 0,
    });

    fig.axes[1].projection = AxesProjection::Geo {
        projection: GeoProjection::Hammer,
        show_coastlines: true,
        show_graticules: true,
        ocean_color: None,
        land_color: None,
        show_borders: false,
        show_rivers: false,
        center_lon: 0.0,
        lonlim: None,
        latlim: None,
        boundinglat: None,
        lon_step: None,
        lat_step: None,
        show_labels: false,
        show_lon_labels: None,
        show_lat_labels: None,
        dms: false,
        show_lakes: false,
        round_boundary: true,
        show_minor_graticules: None,
        coast_color: None,
        border_color: None,
        river_color: None,
        lake_color: None,
        show_innerborders: false,
        innerborders_color: None,
        lon_label_sides: None,
        lat_label_sides: None,
        rotate_labels: false,
        lon_lines: None,
        lat_lines: None,
    };
    fig.axes[2].projection = AxesProjection::Geo {
        projection: GeoProjection::NorthPolarStereo { center_lon: 0.0 },
        show_coastlines: true,
        show_graticules: true,
        ocean_color: None,
        land_color: None,
        show_borders: false,
        show_rivers: false,
        center_lon: 0.0,
        lonlim: None,
        latlim: None,
        boundinglat: None,
        lon_step: None,
        lat_step: None,
        show_labels: false,
        show_lon_labels: None,
        show_lat_labels: None,
        dms: false,
        show_lakes: false,
        round_boundary: true,
        show_minor_graticules: None,
        coast_color: None,
        border_color: None,
        river_color: None,
        lake_color: None,
        show_innerborders: false,
        innerborders_color: None,
        lon_label_sides: None,
        lat_label_sides: None,
        rotate_labels: false,
        lon_lines: None,
        lat_lines: None,
    };

    let layout = solve_layout(&fig).unwrap();
    let scene = SceneCache::build(&fig, &layout).unwrap();
    assert!(scene.labels.iter().any(|l| l.text == "30'"));

    let retained = RetainedGpuScene::build(&fig, &layout, &RenderOptions::fast(96.0)).unwrap();
    fig.axes[0].config.xlim = Some((10.0, 54.0));
    fig.axes[0].config.ylim = Some((10.0, 54.0));
    let panned = retained
        .render_interactive(&fig, 96.0, false, true)
        .unwrap();
    assert!(panned.width > 0 && panned.height > 0);
}

#[test]
fn wave_b_new_scales_and_eight_geo_projections_wgpu() {
    use plotato_core::{AxesProjection, GeoProjection, ScaleKind};

    // 1. Figure with Logit, Power, SineLat, Inverse, and MercatorLat scales
    let mut fig = FigureSpec::subplots(2, 3);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    fig.add_line(
        0,
        vec![0.02, 0.25, 0.5, 0.75, 0.98],
        vec![0.05, 0.2, 0.5, 0.8, 0.95],
        None,
    )
    .unwrap();
    fig.axes[0].config.xscale = ScaleKind::Logit;
    fig.axes[0].config.yscale = ScaleKind::Logit;

    fig.add_line(
        1,
        vec![-9.0, -4.0, 0.0, 4.0, 9.0],
        vec![0.0, 1.0, 4.0, 9.0, 16.0],
        None,
    )
    .unwrap();
    fig.axes[1].config.xscale = ScaleKind::Power {
        gamma: 0.5,
        inverse: false,
    };
    fig.axes[1].config.yscale = ScaleKind::Power {
        gamma: 0.5,
        inverse: false,
    };

    fig.add_line(
        2,
        vec![0.0, 1.0, 2.0, 3.0],
        vec![-60.0, -20.0, 20.0, 60.0],
        None,
    )
    .unwrap();
    fig.axes[2].config.yscale = ScaleKind::SineLat;

    fig.add_line(3, vec![1.0, 2.0, 5.0, 10.0], vec![1.0, 2.0, 4.0, 8.0], None)
        .unwrap();
    fig.axes[3].config.xscale = ScaleKind::Inverse;
    fig.axes[3].config.yscale = ScaleKind::Inverse;

    fig.add_line(
        4,
        vec![0.0, 1.0, 2.0, 3.0],
        vec![-70.0, -20.0, 20.0, 70.0],
        None,
    )
    .unwrap();
    fig.axes[4].config.yscale = ScaleKind::MercatorLat { thresh: 85.0 };

    let img = render_rgba_with_options(&fig, &RenderOptions::fast(72.0))
        .expect("wgpu render with new ScaleKinds should succeed");
    assert!(img.width > 0 && img.height > 0);

    // 2. All 8 new GeoProjection variants (including KavrayskiyVII, WinkelTripel, NorthPolarLaea)
    for proj in [
        GeoProjection::KavrayskiyVII { center_lon: 0.0 },
        GeoProjection::WinkelTripel { center_lon: 0.0 },
        GeoProjection::NorthPolarAeqd { center_lon: 0.0 },
        GeoProjection::SouthPolarAeqd { center_lon: 0.0 },
        GeoProjection::NorthPolarLaea { center_lon: 0.0 },
        GeoProjection::SouthPolarLaea { center_lon: 0.0 },
        GeoProjection::NorthPolarGnomonic { center_lon: 0.0 },
        GeoProjection::SouthPolarGnomonic { center_lon: 0.0 },
        GeoProjection::Healpix { center_lon: 0.0 },
        GeoProjection::Spilhaus,
        GeoProjection::ObliqueMercator {
            center_lon: 0.0,
            center_lat: 0.0,
            azimuth_deg: 45.0,
        },
        GeoProjection::NaturalEarth { center_lon: 0.0 },
        GeoProjection::NaturalEarthII { center_lon: 0.0 },
        GeoProjection::WagnerIV { center_lon: 0.0 },
        GeoProjection::WagnerVII { center_lon: 0.0 },
        GeoProjection::Bonne {
            center_lon: 0.0,
            std_parallel: 40.0,
        },
        GeoProjection::TwoPointEquidistant {
            lon1: -60.0,
            lat1: 30.0,
            lon2: 60.0,
            lat2: 30.0,
        },
    ] {
        let mut gfig = FigureSpec::subplots(1, 1);
        gfig.axes[0].projection = AxesProjection::Geo {
            projection: proj,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: None,
            land_color: Some(Color::from_hex("#d9e3d8").unwrap()),
            show_borders: false,
            show_rivers: false,
            center_lon: 0.0,
            lonlim: None,
            latlim: None,
            boundinglat: None,
            lon_step: None,
            lat_step: None,
            show_labels: true,
            show_lon_labels: None,
            show_lat_labels: None,
            dms: false,
            show_lakes: false,
            round_boundary: true,
            show_minor_graticules: None,
            coast_color: None,
            border_color: None,
            river_color: None,
            lake_color: None,
            show_innerborders: false,
            innerborders_color: None,
            lon_label_sides: None,
            lat_label_sides: None,
            rotate_labels: false,
            lon_lines: None,
            lat_lines: None,
        };
        let gimg = render_rgba_with_options(&gfig, &RenderOptions::fast(72.0))
            .expect("wgpu render with new GeoProjection should succeed");
        assert!(gimg.width > 0 && gimg.height > 0);
    }

    // 3. Logicle biexponential scale WGPU/CPU rendering
    let mut lfig = FigureSpec::subplots(1, 1);
    lfig.add_line(
        0,
        vec![-300.0, 0.0, 100.0, 10_000.0, 200_000.0],
        vec![-100.0, 0.0, 500.0, 25_000.0, 150_000.0],
        Some("Logicle"),
    )
    .unwrap();
    lfig.axes[0].config.xscale = ScaleKind::logicle_default();
    lfig.axes[0].config.yscale = ScaleKind::logicle_default();
    let limg = render_rgba_with_options(&lfig, &RenderOptions::fast(72.0))
        .expect("wgpu render with Logicle scale should succeed");
    assert!(limg.width > 0 && limg.height > 0);
}
