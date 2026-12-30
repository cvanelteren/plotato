use super::*;

#[test]
fn wave_b_new_scales_and_eight_geo_projections_svg() {
    use plotato_core::ScaleKind;
    use plotato_geo::GeoProjection;

    // 1. All 5 new ScaleKind variants
    let mut fig = FigureSpec::subplots(2, 3);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    // Logit x & y
    fig.add_line(
        0,
        vec![0.01, 0.25, 0.5, 0.75, 0.99],
        vec![0.05, 0.3, 0.5, 0.7, 0.95],
        Some("Logit"),
    )
    .unwrap();
    let ax0 = fig.axes_mut(0).unwrap();
    ax0.config.xscale = ScaleKind::Logit;
    ax0.config.yscale = ScaleKind::Logit;

    // Power { gamma: 0.5, inverse: false }
    fig.add_line(
        1,
        vec![-16.0, -4.0, 0.0, 4.0, 16.0],
        vec![0.0, 4.0, 9.0, 16.0, 25.0],
        Some("Power"),
    )
    .unwrap();
    let ax1 = fig.axes_mut(1).unwrap();
    ax1.config.xscale = ScaleKind::Power {
        gamma: 0.5,
        inverse: false,
    };
    ax1.config.yscale = ScaleKind::Power {
        gamma: 0.5,
        inverse: false,
    };

    // Inverse
    fig.add_line(
        2,
        vec![1.0, 2.0, 5.0, 10.0],
        vec![0.5, 1.0, 2.0, 5.0],
        Some("Inverse"),
    )
    .unwrap();
    let ax2 = fig.axes_mut(2).unwrap();
    ax2.config.xscale = ScaleKind::Inverse;
    ax2.config.yscale = ScaleKind::Inverse;

    // SineLat
    fig.add_line(
        3,
        vec![0.0, 1.0, 2.0, 3.0],
        vec![-60.0, -30.0, 30.0, 60.0],
        Some("SineLat"),
    )
    .unwrap();
    fig.axes_mut(3).unwrap().config.yscale = ScaleKind::SineLat;

    // MercatorLat
    fig.add_line(
        4,
        vec![0.0, 1.0, 2.0, 3.0],
        vec![-75.0, -30.0, 30.0, 75.0],
        Some("MercatorLat"),
    )
    .unwrap();
    fig.axes_mut(4).unwrap().config.yscale = ScaleKind::MercatorLat { thresh: 85.0 };

    let svg = render_svg(&fig).expect("SVG with all 5 new ScaleKinds should render");
    assert_valid_svg_xml(&svg);
    assert!(
        svg.contains("°"),
        "latitude scale ticks should include degree symbol"
    );

    // 2. All 8 new GeoProjection variants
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
        gfig.axes_mut(0).unwrap().projection =
            geo_proj_default(proj, true, true, None, None, false, false);
        if let AxesProjection::Geo { show_labels, .. } = &mut gfig.axes_mut(0).unwrap().projection {
            *show_labels = true;
        }
        let gsvg = render_svg(&gfig).expect("new GeoProjection SVG should render");
        assert_valid_svg_xml(&gsvg);
    }

    // 3. Logicle biexponential scale SVG rendering
    let mut lfig = FigureSpec::subplots(1, 1);
    lfig.add_line(
        0,
        vec![-300.0, 0.0, 100.0, 1_000.0, 10_000.0, 200_000.0],
        vec![-150.0, 0.0, 200.0, 5_000.0, 50_000.0, 180_000.0],
        Some("Logicle"),
    )
    .unwrap();
    lfig.axes_mut(0).unwrap().config.xscale = ScaleKind::logicle_default();
    lfig.axes_mut(0).unwrap().config.yscale = ScaleKind::logicle_default();
    let lsvg = render_svg(&lfig).expect("Logicle SVG should render");
    assert_valid_svg_xml(&lsvg);
    assert!(lsvg.contains(">0<"), "Logicle SVG should render zero tick");
}

#[test]
fn wave_2_geo_2d_gridded_overlays_and_new_norms() {
    use plotato_core::{ColorNorm, ScaleKind};
    use plotato_geo::GeoProjection;

    let mut fig = FigureSpec::subplots(2, 2);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    // 0: Geo QuadMesh including antimeridian-crossing edge
    let ax0 = fig.axes_mut(0).unwrap();
    ax0.projection = geo_proj_default(
        GeoProjection::Robinson,
        true,
        true,
        None,
        None,
        false,
        false,
    );
    ax0.config.color_norm = ColorNorm::Diverging {
        vcenter: 0.0,
        fair: true,
    };
    ax0.add_series(SeriesSpec::QuadMesh {
        x_edges: vec![-180.0, -90.0, 0.0, 90.0, 175.0, 185.0],
        y_edges: vec![-60.0, 0.0, 60.0],
        z: vec![-2.0, -1.0, 0.5, 1.5, 2.0, -1.5, -0.5, 1.0, 2.5, 3.0],
        nrows: 2,
        ncols: 5,
        colormap: "BuRd".to_string(),
        vmin: Some(-3.0),
        vmax: Some(3.0),
        alpha: 0.85,
        edgecolor: None,
        linewidth: None,
        label: None,
        zorder: 2,
    });

    // 1: Geo Image
    let ax1 = fig.axes_mut(1).unwrap();
    ax1.projection = geo_proj_default(
        GeoProjection::PlateCarree,
        true,
        false,
        None,
        None,
        false,
        false,
    );
    ax1.config.color_norm = ColorNorm::Segmented(vec![0.0, 2.0, 10.0]);
    ax1.add_series(SeriesSpec::Image {
        data: vec![0.5, 1.5, 5.0, 9.0],
        nrows: 2,
        ncols: 2,
        extent: Some([-120.0, 120.0, -45.0, 45.0]),
        colormap: "Viridis".to_string(),
        vmin: Some(0.0),
        vmax: Some(10.0),
        origin_lower: true,
        interpolation: Interpolation::Nearest,
        alpha: 0.8,
        label: None,
        zorder: 2,
    });

    // 2: Geo Contour + Contourf
    let ax2 = fig.axes_mut(2).unwrap();
    ax2.projection = geo_proj_default(
        GeoProjection::Mollweide,
        true,
        true,
        None,
        None,
        false,
        false,
    );
    ax2.config.color_norm = ColorNorm::Power { gamma: 1.5 };
    let lons: Vec<f64> = vec![-120.0, -40.0, 40.0, 120.0];
    let lats: Vec<f64> = vec![-60.0, -20.0, 20.0, 60.0];
    let mut zvals = Vec::new();
    for &la in &lats {
        for &lo in &lons {
            zvals.push((lo / 60.0).cos() + (la / 45.0).sin());
        }
    }
    ax2.add_series(SeriesSpec::Contour {
        x: lons.clone(),
        y: lats.clone(),
        z: zvals.clone(),
        nrows: 4,
        ncols: 4,
        levels: vec![-1.5, -0.5, 0.5, 1.5],
        filled: true,
        extend: plotato_core::ColorbarExtend::Neither,
        colormap: "Plasma".to_string(),
        vmin: None,
        vmax: None,
        linewidth: 1.0,
        linewidths: None,
        linestyles: None,
        alpha: 0.75,
        label: None,
        zorder: 2,
    });
    ax2.add_series(SeriesSpec::Contour {
        x: lons,
        y: lats,
        z: zvals,
        nrows: 4,
        ncols: 4,
        levels: vec![-1.0, 0.0, 1.0],
        filled: false,
        extend: plotato_core::ColorbarExtend::Neither,
        colormap: "Inferno".to_string(),
        vmin: None,
        vmax: None,
        linewidth: 1.2,
        linewidths: None,
        linestyles: None,
        alpha: 1.0,
        label: None,
        zorder: 3,
    });

    // 3: Cutoff scale + SymLog norm + Symlog linscale
    let ax3 = fig.axes_mut(3).unwrap();
    ax3.config.xscale = ScaleKind::Cutoff {
        thresholds: vec![1.0, 10.0],
        scales: vec![1.0, 0.1, 1.0],
    };
    ax3.config.yscale = ScaleKind::Symlog {
        linthresh: 1.0,
        linscale: 2.0,
        base: 10.0,
    };
    ax3.config.color_norm = ColorNorm::SymLog {
        linthresh: 1.0,
        linscale: 1.0,
        base: 10.0,
    };
    ax3.add_series(SeriesSpec::Scatter {
        x: vec![0.5, 5.0, 15.0],
        y: vec![-10.0, 0.5, 10.0],
        sizes: vec![25.0],
        color: Color::BLACK,
        c_values: Some(vec![-5.0, 0.0, 5.0]),
        colormap: Some("BuRd".to_string()),
        vmin: Some(-10.0),
        vmax: Some(10.0),
        marker: MarkerShape::Circle,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        label: None,
        zorder: 1,
        source_len: None,
        source_indices: None,
    });

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    assert!(svg.contains("<polygon points="));
    assert!(svg.contains("shape-rendering=\"crispEdges\""));
}

#[test]
fn tier2_geo_regional_labels_lakes_polar_compass_sector_and_taylor_custom() {
    use plotato_geo::GeoProjection;

    let mut fig = FigureSpec::subplots(2, 2);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    // 0: Regional Geo (Great Lakes / North America) + labels + lakes + custom colors
    {
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.projection = AxesProjection::Geo {
            projection: GeoProjection::LambertConformal {
                center_lon: -85.0,
                center_lat: 44.0,
                std_parallels: (35.0, 50.0),
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_hex("#d8eaf8").unwrap()),
            land_color: Some(Color::from_hex("#f0ece1").unwrap()),
            show_borders: true,
            show_rivers: true,
            center_lon: -85.0,
            lonlim: Some((-100.0, -70.0)),
            latlim: Some((35.0, 55.0)),
            boundinglat: None,
            lon_step: Some(10.0),
            lat_step: Some(5.0),
            show_labels: true,
            show_lon_labels: Some(true),
            show_lat_labels: Some(true),
            dms: false,
            show_lakes: true,
            round_boundary: false,
            show_minor_graticules: Some(true),
            coast_color: Some(Color::from_hex("#112233").unwrap()),
            border_color: Some(Color::from_hex("#445566").unwrap()),
            river_color: Some(Color::from_hex("#2266aa").unwrap()),
            lake_color: Some(Color::from_hex("#77bbee").unwrap()),
            show_innerborders: false,
            innerborders_color: None,
            lon_label_sides: None,
            lat_label_sides: None,
            rotate_labels: false,
            lon_lines: None,
            lat_lines: None,
        };
        ax0.set_title("Great Lakes Regional");
    }

    // 1: Polar compass + sector (theta0_deg=90, theta_dir=-1, thetalim=(0, 180), r0, labels)
    {
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.projection = AxesProjection::Polar;
        ax1.config.polar = PolarConfig {
            theta0_deg: 90.0,
            theta_dir: -1.0,
            thetalim: Some((0.0, 180.0)),
            r0: Some(1.0),
            r_label_pos_deg: 45.0,
            show_r_border: true,
            r_scale_log: false,
            theta_step_deg: Some(30.0),
            theta_label: Some("Compass Bearing".into()),
            r_label: Some("Range (km)".into()),
        };
        ax1.add_line(
            vec![0.0, std::f64::consts::FRAC_PI_2, std::f64::consts::PI],
            vec![2.0, 4.0, 3.0],
            Some("Track"),
            &Theme::ultraplot(),
        );
        ax1.set_title("Polar Compass Sector");
    }

    // 2: Taylor Q1 with corr_ticks, theta_unit="deg", and corr_label
    {
        let ax2 = fig.axes_mut(2).unwrap();
        ax2.projection = AxesProjection::Taylor {
            quadrant: 1,
            std_max: Some(1.5),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: vec![0.0, 0.5, 0.8660254, 1.0],
            theta_unit: Some("deg".into()),
            corr_label: Some("Phase Angle".into()),
        };
        ax2.add_scatter(vec![0.8], vec![0.5], Some("M1"), &Theme::ultraplot());
        ax2.set_title("Taylor Deg");
    }

    // 3: Taylor Q4 with theta_unit="rad" and corr_label
    {
        let ax3 = fig.axes_mut(3).unwrap();
        ax3.projection = AxesProjection::Taylor {
            quadrant: 4,
            std_max: Some(1.5),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: vec![-1.0, 0.0, 1.0],
            theta_unit: Some("rad".into()),
            corr_label: Some("Full Correlation".into()),
        };
        ax3.add_scatter(
            vec![0.5, -0.5],
            vec![0.5, -0.5],
            Some("M4"),
            &Theme::ultraplot(),
        );
        ax3.set_title("Taylor Q4");
    }

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    // Geo regional labels, lakes, and custom feature colors
    assert!(svg.contains("#77bbee"), "lake_color should be emitted");
    assert!(svg.contains("#112233"), "coast_color should be emitted");
    assert!(svg.contains("#445566"), "border_color should be emitted");
    assert!(svg.contains("#2266aa"), "river_color should be emitted");
    assert!(
        svg.contains("90°W") || svg.contains("80°W"),
        "Geo meridian label expected"
    );
    assert!(
        svg.contains("40°N") || svg.contains("45°N"),
        "Geo parallel label expected"
    );
    // Polar compass/sector labels
    assert!(svg.contains(">Compass Bearing</text>"));
    assert!(svg.contains(">Range (km)</text>"));
    assert!(svg.contains(">30°</text>"));
    assert!(svg.contains(">180°</text>"));
    // Taylor corr_label & theta_unit ("deg" & "rad")
    assert!(svg.contains(">Phase Angle</text>"));
    assert!(svg.contains(">Full Correlation</text>"));
    assert!(svg.contains(">60°</text>"));
    assert!(svg.contains(">1.57</text>"));
    assert!(svg.contains(">3.14</text>"));
}
