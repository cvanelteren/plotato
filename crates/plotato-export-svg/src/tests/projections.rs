use super::{assert_valid_svg_xml, geo_proj_default};
use crate::render_svg;
use plotato_core::{
    AxesProjection, Camera3D, FigureSpec, Interpolation, PolarConfig, SeriesSpec, StepMode,
};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, Theme};

#[test]
fn three_d_axes_surface_mesh_scatter_line_and_painters_sort() {
    let mut fig = FigureSpec::subplots(1, 1);
    let ax = fig.axes_mut(0).unwrap();
    ax.projection = AxesProjection::ThreeD(Camera3D::default());
    ax.set_title("3D Scene").set_xlabel("X").set_ylabel("Y");
    ax.config.zlabel = Some("Z".to_string());

    // 3x3 Surface3D
    ax.add_series(SeriesSpec::Surface3D {
        x: vec![-1.0, 0.0, 1.0],
        y: vec![-1.0, 0.0, 1.0],
        z: vec![0.0, 0.5, 0.0, 0.5, 1.5, 0.5, 0.0, 0.5, 0.0],
        nrows: 3,
        ncols: 3,
        colormap: "BuRd".to_string(),
        vmin: Some(0.0),
        vmax: Some(1.5),
        wireframe: true,
        alpha: 0.95,
        label: None,
        vertex_colors: None,
    });

    // Mesh3D tetrahedron
    ax.add_series(SeriesSpec::Mesh3D {
        vertices: vec![
            [0.0, 0.0, 0.2],
            [0.5, 0.0, 0.2],
            [0.25, 0.5, 0.2],
            [0.25, 0.25, 0.9],
        ],
        indices: vec![[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
        vertex_colors: None,
        face_color: Color::rgb(0.8, 0.3, 0.2),
        alpha: 0.85,
        label: Some("Tetra".into()),
    });

    // Scatter3D + Line3D
    ax.add_series(SeriesSpec::Scatter3D {
        x: vec![-0.8, 0.8],
        y: vec![-0.8, 0.8],
        z: vec![0.2, 1.2],
        sizes: vec![25.0],
        color: Color::rgb(0.1, 0.6, 0.4),
        c_values: Some(vec![0.0, 1.0]),
        colormap: Some("Viridis".into()),
        vmin: None,
        vmax: None,
        alpha: 1.0,
        label: Some("Pts3D".into()),
    });
    ax.add_series(SeriesSpec::Line3D {
        x: vec![-0.8, 0.0, f64::NAN, 0.2, 0.8],
        y: vec![-0.8, 0.0, 0.0, 0.2, 0.8],
        z: vec![0.1, 1.0, 0.0, 0.8, 1.4],
        color: Color::BLACK,
        linewidth: 1.4,
        alpha: 1.0,
        label: Some("Line3D".into()),
    });

    let svg = render_svg(&fig).unwrap();
    assert!(svg.contains("3D Scene"));
    assert!(svg.contains("<polygon points="));
    assert!(svg.contains("<circle cx="));
    assert!(svg.contains(">Z</text>"));
}

#[test]
fn polar_projection_rings_spokes_degrees_and_series() {
    use std::f64::consts::{FRAC_PI_2, PI};
    let mut fig = FigureSpec::subplots(1, 1);
    let ax = fig.axes_mut(0).unwrap();
    ax.projection = AxesProjection::Polar;
    ax.set_title("Polar Rose");

    ax.add_series(SeriesSpec::Line {
        x: vec![0.0, FRAC_PI_2, PI, 1.5 * PI],
        y: vec![0.5, 0.8, 0.6, 0.9],
        label: Some("Spiral".into()),
        color: Color::rgb(0.2, 0.4, 0.8),
        linewidth: 1.5,
        linestyle: LineStyle::Solid,
        marker: MarkerShape::Circle,
        markersize: 4.0,
        alpha: 1.0,
        step: StepMode::None,
        zorder: 2,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        bounds_override: None,
        exclude_from_bounds: false,
    });
    ax.add_series(SeriesSpec::Scatter {
        x: vec![0.4, 2.2],
        y: vec![0.3, 0.7],
        sizes: vec![20.0, 30.0],
        color: Color::rgb(0.8, 0.3, 0.2),
        c_values: Some(vec![0.1, 0.9]),
        colormap: Some("Viridis".into()),
        vmin: Some(0.0),
        vmax: Some(1.0),
        marker: MarkerShape::Diamond,
        edgecolor: Some(Color::BLACK),
        edgewidth: 0.5,
        alpha: 0.9,
        label: None,
        zorder: 3,
        source_len: None,
        source_indices: None,
    });
    ax.add_series(SeriesSpec::Bar {
        positions: vec![0.0, FRAC_PI_2, PI],
        heights: vec![0.6, 0.9, 0.4],
        bottoms: Some(vec![0.1, 0.0, 0.2]),
        width: 0.35,
        horizontal: false,
        color: Color::rgb(0.2, 0.7, 0.5),
        edgecolor: Some(Color::BLACK),
        edgewidth: 0.5,
        alpha: 0.65,
        label: Some("Wedges".into()),
        category_labels: None,
        hatch: HatchPattern::None,
        zorder: 1,
    });
    ax.add_series(SeriesSpec::FillBetween {
        x: vec![0.0, 0.8, 1.6, 2.4],
        y1: vec![0.4, 0.7, 0.6, 0.8],
        y2: vec![0.2, 0.3, 0.25, 0.35],
        color: Color::rgb(0.5, 0.3, 0.7),
        alpha: 0.25,
        edgecolor: None,
        edgewidth: 0.0,
        label: None,
        hatch: HatchPattern::None,
        zorder: 0,
    });

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    for deg in [0, 45, 90, 135, 180, 225, 270, 315] {
        assert!(svg.contains(&format!(">{deg}°</text>")), "missing {deg}°");
    }
    assert!(svg.contains("-polar\""));
    assert!(svg.contains("A ")); // Polar bar arc wedges
}

#[test]
fn geo_robinson_and_orthographic_projections() {
    use plotato_geo::GeoProjection;
    let mut fig = FigureSpec::subplots(1, 2);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    // 0: Robinson
    {
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.projection = geo_proj_default(
            GeoProjection::Robinson,
            true,
            true,
            Some(Color::from_rgba8(210, 232, 248, 255)),
            Some(Color::from_rgba8(228, 224, 210, 255)),
            false,
            false,
        );
        ax0.set_title("Robinson");
        ax0.add_series(SeriesSpec::Line {
            x: vec![-74.0, -0.1, 139.7],
            y: vec![40.7, 51.5, 35.7],
            label: Some("Flight".into()),
            color: Color::rgb(0.85, 0.2, 0.2),
            linewidth: 1.4,
            linestyle: LineStyle::Dashed,
            marker: MarkerShape::Circle,
            markersize: 4.0,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 2,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        ax0.add_series(SeriesSpec::Scatter {
            x: vec![-122.4, 2.35, 151.2],
            y: vec![37.8, 48.85, -33.9],
            sizes: vec![24.0],
            color: Color::BLACK,
            c_values: Some(vec![10.0, 20.0, 30.0]),
            colormap: Some("Plasma".into()),
            vmin: None,
            vmax: None,
            marker: MarkerShape::Star,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 3,
            source_len: None,
            source_indices: None,
        });
        ax0.add_series(SeriesSpec::Quiver {
            x: vec![-40.0, 20.0],
            y: vec![20.0, -10.0],
            u: vec![5.0, -4.0],
            v: vec![3.0, 6.0],
            color: Color::rgb(0.1, 0.2, 0.6),
            scale: None,
            linewidth: 1.0,
            head_length: 4.0,
            head_width: 3.0,
            alpha: 0.9,
            label: None,
            zorder: 4,
        });
    }

    // 1: Orthographic
    {
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.projection = geo_proj_default(
            GeoProjection::Orthographic {
                center_lon: 15.0,
                center_lat: 25.0,
            },
            true,
            true,
            None,
            None,
            false,
            false,
        );
        ax1.set_title("Orthographic");
        ax1.add_series(SeriesSpec::Line {
            x: vec![-10.0, 15.0, 35.0, 160.0],
            y: vec![40.0, 25.0, 10.0, -20.0],
            label: None,
            color: Color::rgb(0.9, 0.3, 0.1),
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 4.0,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 1,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
    }

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    assert!(svg.contains("-geo\""));
    assert!(svg.contains("Robinson"));
    assert!(svg.contains("Orthographic"));
    assert!(svg.contains("stroke-dasharray=\"2.0,2.0\""));
}

#[test]
fn globe_3d_projection_and_lonlat_overlays() {
    let mut fig = FigureSpec::subplots(1, 1);
    let ax = fig.axes_mut(0).unwrap();
    ax.projection = AxesProjection::Globe3D {
        camera: Camera3D {
            elev_deg: 25.0,
            azim_deg: 20.0,
            ..Camera3D::default()
        },
        show_coastlines: true,
        show_graticules: true,
        ocean_color: Color::from_rgba8(40, 88, 145, 255),
        land_color: Color::from_rgba8(118, 158, 102, 255),
        show_borders: false,
        show_rivers: false,
    };
    ax.set_title("3D Globe");
    ax.add_series(SeriesSpec::Line {
        x: vec![-10.0, 10.0, 30.0, 50.0],
        y: vec![15.0, 25.0, 30.0, 20.0],
        label: None,
        color: Color::from_rgba8(230, 80, 40, 255),
        linewidth: 1.6,
        linestyle: LineStyle::Solid,
        marker: MarkerShape::Circle,
        markersize: 3.5,
        alpha: 1.0,
        step: StepMode::None,
        zorder: 2,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        bounds_override: None,
        exclude_from_bounds: false,
    });
    ax.add_series(SeriesSpec::Scatter {
        x: vec![0.0, 25.0],
        y: vec![51.5, 30.0],
        sizes: vec![25.0],
        color: Color::WHITE,
        c_values: Some(vec![0.0, 1.0]),
        colormap: Some("Fire".into()),
        vmin: None,
        vmax: None,
        marker: MarkerShape::Circle,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        label: None,
        zorder: 3,
        source_len: None,
        source_indices: None,
    });

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    assert!(svg.contains("3D Globe"));
    assert!(svg.contains("<radialGradient"));
    assert!(svg.contains("-globe\""));
    assert!(svg.contains("<path d="));
    assert!(svg.contains("<circle cx="));
    assert!(svg.contains("stroke=\"#4a5568\" stroke-width=\"0.55\""));
    assert!(svg.contains("stroke=\"#22252a\" stroke-width=\"0.85\""));
    assert!(!svg.contains("<polygon points="));

    // Verify camera rotation changes rendered globe geometry and excludes back-hemisphere scatter
    let mut fig2 = FigureSpec::subplots(1, 1);
    let ax2 = fig2.axes_mut(0).unwrap();
    ax2.projection = AxesProjection::Globe3D {
        camera: Camera3D {
            elev_deg: -35.0,
            azim_deg: -140.0,
            ..Camera3D::default()
        },
        show_coastlines: true,
        show_graticules: true,
        ocean_color: Color::from_rgba8(40, 88, 145, 255),
        land_color: Color::from_rgba8(118, 158, 102, 255),
        show_borders: false,
        show_rivers: false,
    };
    ax2.add_series(SeriesSpec::Scatter {
        x: vec![40.0], // back hemisphere relative to azim -140
        y: vec![40.0],
        sizes: vec![36.0],
        color: Color::rgb(1.0, 0.0, 0.0),
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: MarkerShape::Square,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        label: None,
        zorder: 3,
        source_len: None,
        source_indices: None,
    });
    let svg2 = render_svg(&fig2).unwrap();
    assert_valid_svg_xml(&svg2);
    assert!(!svg2.contains("<rect ") || !svg2.contains("#ff0000"));
    assert_ne!(svg, svg2);
}

#[test]
fn geo_and_globe_3d_borders_rivers_and_20deg_graticules() {
    use plotato_geo::GeoProjection;

    let mut fig = FigureSpec::subplots(1, 2);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    fig.axes_mut(0).unwrap().projection = geo_proj_default(
        GeoProjection::Orthographic {
            center_lon: 10.0,
            center_lat: 30.0,
        },
        true,
        true,
        None,
        None,
        true,
        true,
    );

    fig.axes_mut(1).unwrap().projection = AxesProjection::Globe3D {
        camera: Camera3D {
            elev_deg: 28.0,
            azim_deg: -55.0,
            ..Camera3D::default()
        },
        show_coastlines: true,
        show_graticules: true,
        ocean_color: Color::from_rgba8(40, 88, 145, 255),
        land_color: Color::from_rgba8(118, 158, 102, 255),
        show_borders: true,
        show_rivers: true,
    };

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    assert!(svg.contains("stroke=\"#64748b\" stroke-width=\"0.40\""));
    assert!(svg.contains("stroke=\"#4a90d9\" stroke-width=\"0.50\""));
}

#[test]
fn taylor_diagram_q1_and_q2_render_correctly() {
    let mut fig = FigureSpec::subplots(1, 2);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    {
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.projection = AxesProjection::Taylor {
            quadrant: 1,
            std_max: Some(2.0),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: Vec::new(),
            theta_unit: None,
            corr_label: None,
        };
        ax0.set_title("Taylor Q1");
        ax0.add_scatter(
            vec![0.8, 1.1],
            vec![0.6, 0.7],
            Some("Models"),
            &Theme::ultraplot(),
        );
    }

    {
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.projection = AxesProjection::Taylor {
            quadrant: 2,
            std_max: Some(1.5),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: Vec::new(),
            theta_unit: None,
            corr_label: None,
        };
        ax1.set_title("Taylor Q2");
        ax1.add_scatter(
            vec![-0.4, 0.9],
            vec![0.8, 0.4],
            Some("Models Q2"),
            &Theme::ultraplot(),
        );
    }

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    assert!(svg.contains("clipPath id=\"clip-ax-0-taylor\""));
    assert!(svg.contains("clipPath id=\"clip-ax-1-taylor\""));
    assert!(svg.contains(">0.99</text>"));
    assert!(svg.contains(">-0.99</text>"));
    assert!(svg.contains(">0.0</text>"));
    // Dashed RMSD circles around ref_std
    assert!(svg.contains("<circle cx="));
}

#[test]
fn wcs_overlays_beam_scalebar_and_new_geo_projections() {
    use plotato_geo::{
        GeoProjection, WcsBeamSpec, WcsOverlaySpec, WcsProjection, WcsScalebarSpec, WcsSpec,
    };

    let mut fig = FigureSpec::subplots(1, 2);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    let mut wcs = WcsSpec {
        projection: WcsProjection::Tan,
        crpix: [32.5, 32.5],
        crval: [180.0, 30.0],
        cd: [[-0.01, 0.0], [0.0, 0.01]],
        grid_linestyle: ":".into(),
        grid_linewidth: 0.9,
        ..WcsSpec::default()
    };
    wcs.overlays.push(WcsOverlaySpec {
        frame: "GALACTIC".into(),
        show_grid: true,
        grid_color_hex: None, // defaults to #00D4FF
        grid_alpha: 0.7,
        grid_linestyle: "--".into(),
        grid_linewidth: 0.8,
        spacing_lon_deg: None,
        spacing_lat_deg: None,
        formatter_lon: Default::default(),
        formatter_lat: Default::default(),
        show_top_ticks: true,
        show_right_ticks: true,
        label_lon: Some("l".into()),
        label_lat: Some("b".into()),
    });
    wcs.beam = Some(WcsBeamSpec {
        major_deg: 0.08,
        minor_deg: 0.04,
        pa_deg: 35.0,
        corner: "bottom left".into(),
        facecolor_hex: None,
        edgecolor_hex: None,
        frame: true,
        pad_frac: 0.06,
    });
    wcs.scalebar = Some(WcsScalebarSpec {
        length_deg: 0.25,
        label: None,
        corner: "bottom right".into(),
        color_hex: None,
        linewidth: 1.8,
        frame: true,
        pad_frac: 0.06,
    });

    {
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.projection = AxesProjection::Wcs(wcs);
        let data: Vec<f64> = (0..(64 * 64)).map(|i| (i % 64) as f64).collect();
        ax0.series.push(SeriesSpec::Image {
            data,
            nrows: 64,
            ncols: 64,
            extent: Some([-0.5, 63.5, -0.5, 63.5]),
            colormap: "Fire".into(),
            vmin: None,
            vmax: None,
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
    }

    fig.axes_mut(1).unwrap().projection = geo_proj_default(
        GeoProjection::NorthPolarStereo { center_lon: 0.0 },
        true,
        true,
        None,
        None,
        false,
        false,
    );

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    // Default overlay color #00D4FF -> #00d4ff
    assert!(svg.contains("#00d4ff"));
    // Beam ellipse
    assert!(svg.contains("<ellipse "));
    // Scalebar auto-formatted 0.25 deg -> 15' (XML-escaped as 15&apos;)
    assert!(svg.contains(">15&apos;</text>"));
    // Also ensure remaining 5 new GeoProjections render without error
    for proj in [
        GeoProjection::Hammer,
        GeoProjection::Aitoff,
        GeoProjection::Sinusoidal,
        GeoProjection::EckertIV,
        GeoProjection::SouthPolarStereo { center_lon: 0.0 },
    ] {
        let mut gfig = FigureSpec::subplots(1, 1);
        gfig.axes_mut(0).unwrap().projection =
            geo_proj_default(proj, true, true, None, None, false, false);
        let gsvg = render_svg(&gfig).unwrap();
        assert_valid_svg_xml(&gsvg);
    }
}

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

#[test]
fn geo_barbs_renders_calm_barbs_and_pennants() {
    use plotato_geo::GeoProjection;

    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].projection = geo_proj_default(
        GeoProjection::Robinson,
        true,
        true,
        None,
        Some(Color::TRANSPARENT),
        false,
        false,
    );
    fig.axes[0].add_series(SeriesSpec::Barbs {
        x: vec![-90.0, -30.0, 20.0, 80.0],
        y: vec![20.0, 45.0, -15.0, 35.0],
        u: vec![0.0, 5.0, 15.0, 55.0],
        v: vec![0.0, 0.0, 10.0, 20.0],
        color: Color::from_hex("#d9381e").unwrap(),
        length_pt: 14.0,
        linewidth: 1.0,
        alpha: 0.9,
        label: Some("Wind".into()),
        zorder: 3,
        increments: None,
        flip_barb: None,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
    });

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    // Calm circle for (0, 0) wind
    assert!(svg.contains("<circle ") && svg.contains("stroke=\"#d9381e\""));
    // Shaft + full/half barb lines
    assert!(svg.matches("<line ").count() >= 5);
    // 50-kt pennant polygon for (55, 20) wind
    assert!(svg.contains("<polygon ") && svg.contains("fill=\"#d9381e\""));
}

#[test]
fn geo_streamplot_renders_uniform_and_colormapped_streamlines() {
    use plotato_geo::GeoProjection;

    let lons: Vec<f64> = (-120..=120).step_by(20).map(|v| v as f64).collect();
    let lats: Vec<f64> = (-60..=60).step_by(15).map(|v| v as f64).collect();
    let ncols = lons.len();
    let nrows = lats.len();
    let mut u = Vec::with_capacity(nrows * ncols);
    let mut v = Vec::with_capacity(nrows * ncols);
    for &lat in &lats {
        for &lon in &lons {
            u.push(10.0 + 3.0 * (lat.to_radians()).cos());
            v.push(4.0 * (lon.to_radians()).sin());
        }
    }

    // Uniform color on PlateCarree + colormap-colored on Orthographic
    let mut fig = FigureSpec::subplots(1, 2);
    fig.axes[0].projection = geo_proj_default(
        GeoProjection::PlateCarree,
        true,
        false,
        None,
        Some(Color::TRANSPARENT),
        false,
        false,
    );
    fig.axes[0].add_series(SeriesSpec::StreamPlot {
        x: lons.clone(),
        y: lats.clone(),
        u: u.clone(),
        v: v.clone(),
        nrows,
        ncols,
        density: 0.6,
        color: Some(Color::from_hex("#1e6bd6").unwrap()),
        colormap: None,
        linewidth: 1.1,
        arrow_size: 5.0,
        alpha: 0.9,
        label: None,
        zorder: 3,
        vmin: None,
        vmax: None,
        linewidth_range: None,
        linewidth_field: None,
    });

    fig.axes[1].projection = geo_proj_default(
        GeoProjection::Orthographic {
            center_lon: 0.0,
            center_lat: 20.0,
        },
        true,
        false,
        None,
        Some(Color::TRANSPARENT),
        false,
        false,
    );
    fig.axes[1].add_series(SeriesSpec::StreamPlot {
        x: lons,
        y: lats,
        u,
        v,
        nrows,
        ncols,
        density: 0.6,
        color: None,
        colormap: Some("Viridis".into()),
        linewidth: 1.0,
        arrow_size: 4.5,
        alpha: 0.95,
        label: None,
        zorder: 3,
        vmin: None,
        vmax: None,
        linewidth_range: None,
        linewidth_field: None,
    });

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    // Uniform-colored streamline paths + arrowheads
    assert!(svg.contains("stroke=\"#1e6bd6\""));
    assert!(svg.contains("fill=\"#1e6bd6\""));
    // Colormapped streamline segments & arrowheads
    assert!(svg.matches("<line ").count() >= 10);
    assert!(svg.matches("<polygon ").count() >= 4);
}

#[test]
fn geo_fill_between_renders_closed_band_with_hatch_and_splits_dateline() {
    use plotato_geo::GeoProjection;

    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].projection = geo_proj_default(
        GeoProjection::PlateCarree,
        true,
        false,
        None,
        Some(Color::TRANSPARENT),
        false,
        false,
    );
    fig.axes[0].add_series(SeriesSpec::FillBetween {
        x: vec![-120.0, -60.0, 0.0, f64::NAN, 170.0, -170.0, -150.0, -130.0],
        y1: vec![10.0, 20.0, 15.0, 0.0, 20.0, 25.0, 22.0, 18.0],
        y2: vec![-10.0, -5.0, -8.0, 0.0, 5.0, 10.0, 8.0, 4.0],
        color: Color::from_hex("#2a9d8f").unwrap(),
        alpha: 0.45,
        edgecolor: Some(Color::from_hex("#1d4e89").unwrap()),
        edgewidth: 0.9,
        label: Some("Zone".into()),
        hatch: HatchPattern::Slash,
        zorder: 3,
    });

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    assert!(svg.contains("fill=\"#2a9d8f\""));
    assert!(svg.contains("stroke=\"#1d4e89\""));
    assert!(svg.contains("<pattern id=\"clip-ax-0-gh-slash-"));
    assert!(svg.contains("fill=\"url(#clip-ax-0-gh-slash-"));
    // Split at NaN and at the +170 -> -170 dateline jump produces two closed runs (each with base + hatch)
    assert_eq!(svg.matches("fill=\"#2a9d8f\"").count(), 2);
}

#[test]
fn geo_tricontour_filled_and_unfilled_skip_dateline_wrap_and_stay_under_coastlines() {
    use plotato_geo::GeoProjection;

    let mut lon = Vec::new();
    let mut lat = Vec::new();
    let mut z = Vec::new();
    for j in 0..5 {
        for i in 0..6 {
            let lo = -100.0 + i as f64 * 40.0;
            let la = -40.0 + j as f64 * 20.0;
            lon.push(lo);
            lat.push(la);
            z.push((lo / 60.0).cos() + (la / 40.0).sin());
        }
    }

    let mut fig = FigureSpec::subplots(1, 2);
    // Filled TriContour (under coastlines)
    fig.axes[0].projection = geo_proj_default(
        GeoProjection::Robinson,
        true,
        false,
        None,
        Some(Color::TRANSPARENT),
        false,
        false,
    );
    fig.axes[0].add_series(SeriesSpec::TriContour {
        x: lon.clone(),
        y: lat.clone(),
        z: z.clone(),
        triangles: None,
        levels: vec![-1.0, -0.5, 0.0, 0.5, 1.0, 1.5],
        filled: true,
        colormap: "Viridis".into(),
        vmin: Some(-1.0),
        vmax: Some(1.5),
        linewidth: 1.0,
        alpha: 0.85,
        label: None,
        zorder: 1,
    });

    // Unfilled TriContour (lines on top of coastlines)
    fig.axes[1].projection = geo_proj_default(
        GeoProjection::PlateCarree,
        true,
        false,
        None,
        Some(Color::TRANSPARENT),
        false,
        false,
    );
    fig.axes[1].add_series(SeriesSpec::TriContour {
        x: lon,
        y: lat,
        z,
        triangles: None,
        levels: vec![-0.5, 0.0, 0.5, 1.0],
        filled: false,
        colormap: "Plasma".into(),
        vmin: Some(-1.0),
        vmax: Some(1.5),
        linewidth: 1.2,
        alpha: 1.0,
        label: None,
        zorder: 2,
    });

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    // Filled tricontour emits crispEdges band paths
    assert!(svg.contains("shape-rendering=\"crispEdges\""));
    // Unfilled tricontour emits stroked contour lines with linewidth 1.20
    assert!(svg.contains("stroke-width=\"1.20\""));
    // Filled tricontour paths appear BEFORE coastline stroke in axes 0
    let first_band = svg
        .find("shape-rendering=\"crispEdges\"")
        .expect("filled tricontour band path");
    let first_coast = svg
        .find("stroke-width=\"0.55\"")
        .expect("coastline stroke path");
    assert!(
        first_band < first_coast,
        "filled TriContour must render under coastlines"
    );
}

#[test]
fn geo_tricolor_renders_triangles_and_skips_dateline_wrap() {
    use plotato_geo::GeoProjection;

    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].projection = geo_proj_default(
        GeoProjection::PlateCarree,
        true,
        false,
        None,
        Some(Color::TRANSPARENT),
        false,
        false,
    );
    // Triangle 0 is valid (-60..20); Triangle 1 wraps the dateline (-170 to +170) and must be skipped
    fig.axes[0].add_series(SeriesSpec::TriColor {
        x: vec![-60.0, 20.0, -20.0, -170.0, 170.0, 175.0],
        y: vec![-20.0, -20.0, 30.0, 10.0, 10.0, 35.0],
        z: vec![0.1, 0.5, 0.9, 0.2, 0.8, 0.6],
        triangles: Some(vec![[0, 1, 2], [3, 4, 5]]),
        colormap: "Fire".into(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        edgecolor: Some(Color::BLACK),
        edgewidth: 0.4,
        alpha: 0.9,
        label: None,
        zorder: 1,
    });

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    // Exactly 1 triangle rendered (dateline-wrapping triangle skipped)
    assert_eq!(svg.matches("<polygon ").count(), 1);
    let tri_pos = svg.find("<polygon ").unwrap();
    let coast_pos = svg.find("stroke-width=\"0.55\"").unwrap();
    assert!(
        tri_pos < coast_pos,
        "TriColor must render underneath coastlines"
    );
}

#[test]
fn geo_hexbin_renders_projected_hexagons_under_coastlines() {
    use plotato_geo::GeoProjection;

    let mut lon = Vec::new();
    let mut lat = Vec::new();
    for i in 0..8 {
        for j in 0..6 {
            lon.push(-110.0 + i as f64 * 30.0);
            lat.push(-50.0 + j as f64 * 20.0);
        }
    }
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].projection = geo_proj_default(
        GeoProjection::Mollweide,
        true,
        false,
        None,
        Some(Color::TRANSPARENT),
        false,
        false,
    );
    fig.axes[0].add_series(SeriesSpec::HexBin {
        x: lon,
        y: lat,
        gridsize: 8,
        colormap: "Viridis".into(),
        vmin: None,
        vmax: None,
        norm: plotato_core::ColorNorm::Linear,
        alpha: 0.85,
        label: None,
        zorder: 1,
    });

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    assert!(
        svg.matches("<polygon ").count() >= 4,
        "expected hexagonal <polygon> cells in Geo HexBin"
    );
    let hex_pos = svg.find("<polygon ").unwrap();
    let coast_pos = svg.find("stroke-width=\"0.55\"").unwrap();
    assert!(
        hex_pos < coast_pos,
        "HexBin must render underneath coastlines"
    );
}

#[test]
fn polar_errorbar_stem_contour_and_quiver_render_valid_geometry() {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    // 1. Polar ErrorBar (radial yerr + angular xerr + markers)
    let mut fig_eb = FigureSpec::subplots(1, 1);
    fig_eb.axes[0].projection = AxesProjection::Polar;
    fig_eb.axes[0].add_series(SeriesSpec::ErrorBar {
        x: vec![0.3, 1.5, 3.0, 4.8],
        y: vec![1.0, 2.0, 1.5, 2.5],
        xerr: Some(vec![0.15, 0.2, 0.18, 0.12]),
        yerr: Some(vec![0.3, 0.4, 0.25, 0.35]),
        color: Color::from_hex("#c0392b").unwrap(),
        linewidth: 1.2,
        capsize: 3.0,
        xerr_low: None,
        yerr_low: None,
        ecolor: None,
        elinewidth: None,
        capthick: None,
        marker: MarkerShape::Diamond,
        markersize: 4.5,
        alpha: 0.95,
        label: Some("PolarErr".into()),
        zorder: 2,
    });
    let svg_eb = render_svg(&fig_eb).unwrap();
    assert_valid_svg_xml(&svg_eb);
    // Connecting line + 4 angular error arcs (<path>)
    assert!(svg_eb.matches("stroke=\"#c0392b\"").count() >= 5);
    // 4 diamond markers (<polygon>)
    assert_eq!(svg_eb.matches("<polygon ").count(), 4);

    // 2. Polar Stem (with non-zero baseline circle + radial stems + markers)
    let mut fig_stem = FigureSpec::subplots(1, 1);
    fig_stem.axes[0].projection = AxesProjection::Polar;
    fig_stem.axes[0].add_series(SeriesSpec::Stem {
        x: vec![0.0, 1.0, 2.0, 3.5, 5.0],
        y: vec![1.2, 2.4, 1.8, 3.0, 2.1],
        baseline: 0.6,
        line_color: Color::from_hex("#2e86ab").unwrap(),
        marker_color: Color::from_hex("#f18f01").unwrap(),
        linewidth: 1.3,
        markersize: 5.0,
        alpha: 1.0,
        label: Some("PolarStem".into()),
        zorder: 2,
    });
    let svg_stem = render_svg(&fig_stem).unwrap();
    assert_valid_svg_xml(&svg_stem);
    // Baseline circle + 5 radial stems
    assert!(svg_stem.contains("<circle ") && svg_stem.contains("stroke=\"#2e86ab\""));
    assert!(svg_stem.matches("stroke=\"#2e86ab\"").count() >= 6);
    assert_eq!(svg_stem.matches("fill=\"#f18f01\"").count(), 5);

    // 3. Polar Contour (both filled and unfilled on (theta, r, z) grid)
    let n_th = 16;
    let n_r = 6;
    let thetas: Vec<f64> = (0..n_th)
        .map(|i| TAU * i as f64 / (n_th - 1) as f64)
        .collect();
    let rs: Vec<f64> = (0..n_r).map(|j| 0.2 + j as f64 * 0.6).collect();
    let mut z = Vec::with_capacity(n_r * n_th);
    for &rv in &rs {
        for &th in &thetas {
            z.push(rv * (2.0 * th).cos() + 0.5 * rv);
        }
    }
    let mut fig_cnt = FigureSpec::subplots(1, 2);
    fig_cnt.axes[0].projection = AxesProjection::Polar;
    fig_cnt.axes[0].add_series(SeriesSpec::Contour {
        x: thetas.clone(),
        y: rs.clone(),
        z: z.clone(),
        nrows: n_r,
        ncols: n_th,
        levels: vec![-2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
        filled: true,
        extend: plotato_core::ColorbarExtend::Neither,
        colormap: "Viridis".into(),
        vmin: Some(-2.0),
        vmax: Some(3.0),
        linewidth: 1.0,
        linestyles: None,
        alpha: 0.9,
        label: None,
        zorder: 1,
    });
    fig_cnt.axes[1].projection = AxesProjection::Polar;
    fig_cnt.axes[1].add_series(SeriesSpec::Contour {
        x: thetas,
        y: rs,
        z,
        nrows: n_r,
        ncols: n_th,
        levels: vec![-1.0, 0.0, 1.0, 2.0],
        filled: false,
        extend: plotato_core::ColorbarExtend::Neither,
        colormap: "Plasma".into(),
        vmin: Some(-2.0),
        vmax: Some(3.0),
        linewidth: 1.15,
        linestyles: None,
        alpha: 1.0,
        label: None,
        zorder: 2,
    });
    let svg_cnt = render_svg(&fig_cnt).unwrap();
    assert_valid_svg_xml(&svg_cnt);
    assert!(svg_cnt.contains("shape-rendering=\"crispEdges\""));
    assert!(svg_cnt.contains("stroke-width=\"1.15\""));

    // 4. Polar Quiver (auto-scaled + explicit scale)
    let mut fig_q = FigureSpec::subplots(1, 2);
    fig_q.axes[0].projection = AxesProjection::Polar;
    fig_q.axes[0].add_series(SeriesSpec::Quiver {
        x: vec![0.0, FRAC_PI_2, PI, 1.5 * PI],
        y: vec![1.0, 1.5, 2.0, 1.2],
        u: vec![0.5, -0.4, 0.6, 0.3],
        v: vec![0.8, 0.5, -0.3, 0.7],
        color: Color::from_hex("#6a4c93").unwrap(),
        scale: None,
        linewidth: 1.1,
        head_length: 4.5,
        head_width: 3.0,
        alpha: 0.95,
        label: None,
        zorder: 2,
    });
    fig_q.axes[1].projection = AxesProjection::Polar;
    fig_q.axes[1].add_series(SeriesSpec::Quiver {
        x: vec![0.4, 2.2, 4.1],
        y: vec![1.0, 1.5, 2.0],
        u: vec![0.25, -0.2, 0.3],
        v: vec![0.4, 0.3, -0.25],
        color: Color::from_hex("#1982c4").unwrap(),
        scale: Some(1.0),
        linewidth: 1.0,
        head_length: 4.0,
        head_width: 2.8,
        alpha: 1.0,
        label: None,
        zorder: 2,
    });
    let svg_q = render_svg(&fig_q).unwrap();
    assert_valid_svg_xml(&svg_q);
    // 4 auto-scaled arrows + 3 explicitly-scaled arrows = 7 triangular heads
    assert_eq!(svg_q.matches("<polygon ").count(), 7);
    assert!(svg_q.contains("stroke=\"#6a4c93\""));
    assert!(svg_q.contains("stroke=\"#1982c4\""));
}

#[test]
fn geo_cyclic_0_360_grids_shifted_center_lon_and_polar_cap_polygons_render_cleanly() {
    use plotato_core::{ColorbarExtend, PatchSpec, StepMode};
    use plotato_geo::GeoProjection;
    use plotato_style::{HatchPattern, LineStyle};

    // 1. Global [0, 360) QuadMesh + Contourf + Contour across shifted center_lon (0, 180, 65)
    let lons: Vec<f64> = (0..36).map(|i| (i * 10) as f64).collect();
    let x_edges: Vec<f64> = (0..=36).map(|i| -5.0 + (i * 10) as f64).collect();
    let lats: Vec<f64> = (0..13).map(|i| -60.0 + (i * 10) as f64).collect();
    let y_edges: Vec<f64> = (0..=13).map(|i| -65.0 + (i * 10) as f64).collect();
    let mut z = Vec::with_capacity(lats.len() * lons.len());
    for &la in &lats {
        for &lo in &lons {
            z.push(lo.to_radians().cos() * la.to_radians().cos());
        }
    }

    for &clon in &[0.0, 180.0, 65.0] {
        let mut fig = FigureSpec::subplots(1, 2);
        fig.size_in = Some((10.0, 4.2));
        for idx in 0..2 {
            let mut p = geo_proj_default(
                GeoProjection::Robinson,
                true,
                true,
                None,
                None,
                false,
                false,
            );
            if let AxesProjection::Geo {
                ref mut center_lon, ..
            } = p
            {
                *center_lon = clon;
            }
            fig.axes[idx].projection = p;
        }
        fig.axes[0].add_series(SeriesSpec::QuadMesh {
            x_edges: x_edges.clone(),
            y_edges: y_edges.clone(),
            z: z.clone(),
            nrows: lats.len(),
            ncols: lons.len(),
            colormap: "RdBu_r".to_string(),
            vmin: Some(-1.0),
            vmax: Some(1.0),
            alpha: 0.9,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: 1,
        });
        fig.axes[1].add_series(SeriesSpec::Contour {
            x: lons.clone(),
            y: lats.clone(),
            z: z.clone(),
            nrows: lats.len(),
            ncols: lons.len(),
            levels: vec![-1.0, -0.5, 0.0, 0.5, 1.0],
            filled: true,
            extend: ColorbarExtend::Neither,
            colormap: "RdBu_r".to_string(),
            vmin: Some(-1.0),
            vmax: Some(1.0),
            linewidth: 1.0,
            linestyles: None,
            alpha: 0.9,
            label: None,
            zorder: 1,
        });

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        assert!(!svg.contains("NaN"));
        // All 13 * 36 = 468 cells must render (plus 13 split seam cells = 481)
        let poly_count = svg.matches("<polygon ").count();
        assert!(
            poly_count >= lats.len() * lons.len(),
            "center_lon={clon}: expected >= {} quad polygons, got {poly_count}",
            lats.len() * lons.len()
        );
    }

    // 2. Dateline-crossing custom polygon, Arctic polar cap, and 2-pt dateline line across 5 projections
    for proj in [
        GeoProjection::PlateCarree,
        GeoProjection::Robinson,
        GeoProjection::Mollweide,
        GeoProjection::Orthographic {
            center_lon: 175.0,
            center_lat: 15.0,
        },
        GeoProjection::NorthPolarStereo { center_lon: 0.0 },
    ] {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.size_in = Some((6.0, 4.0));
        fig.axes[0].projection = geo_proj_default(proj, true, true, None, None, false, false);
        // Dateline-crossing polygon (Fiji)
        fig.axes[0].add_patch(PatchSpec::Polygon {
            points: vec![
                [172.0, -22.0],
                [-172.0, -22.0],
                [-172.0, -12.0],
                [172.0, -12.0],
            ],
            facecolor: Color::from_hex("#f97316").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.8,
            hatch: HatchPattern::None,
            zorder: None,
            exclude_from_bounds: false,
        });
        // Natural Arctic polar cap
        fig.axes[0].add_patch(PatchSpec::Polygon {
            points: vec![
                [0.0, 74.0],
                [60.0, 74.0],
                [120.0, 74.0],
                [180.0, 74.0],
                [-120.0, 74.0],
                [-60.0, 74.0],
            ],
            facecolor: Color::from_hex("#38bdf8").unwrap(),
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 0.7,
            hatch: HatchPattern::None,
            zorder: None,
            exclude_from_bounds: false,
        });
        // 2-point line crossing the dateline in [0, 360] coordinates
        fig.axes[0].add_series(SeriesSpec::Line {
            x: vec![165.0, 195.0],
            y: vec![30.0, 40.0],
            label: None,
            color: Color::from_hex("#e11d48").unwrap(),
            linewidth: 2.0,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 5,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        assert!(!svg.contains("NaN"));
        assert!(
            svg.contains("#38bdf8"),
            "Arctic cap should render on {:?}",
            proj
        );
    }
}
