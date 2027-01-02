use super::*;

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
        linestyle: plotato_style::LineStyle::Solid,
        dash_pattern: None,
        dash_offset: None,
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
