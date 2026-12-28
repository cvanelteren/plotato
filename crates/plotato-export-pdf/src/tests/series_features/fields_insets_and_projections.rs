use super::*;

#[test]
fn v030_barbs_tricolor_tricontour_insets_and_secondary_axes_produce_valid_pdf() {
    use plotato_core::{AbcLocation, AxesSpec, GridCell, InsetSpec, SecondaryAxisSpec};

    let mut fig = FigureSpec::subplots(2, 2)
        .with_suptitle("v0.3.0 Barbs, Triangulation, Insets & Secondary Axes")
        .with_abc(AbcConfig {
            loc: AbcLocation::OuterLeft,
            ..AbcConfig::default()
        });
    fig.grid.align_row_titles = true;
    let theme = fig.theme.clone();

    // Subplot 0: Barbs (calm, half, full, pennant) + Inset + SecondaryAxes
    if let Some(ax) = fig.axes_mut(0) {
        ax.set_title("Wind Barbs + Inset + SecAxis")
            .set_xlabel("X (km)")
            .set_ylabel("Y (km)");
        ax.add_series(SeriesSpec::Barbs {
            x: vec![0.0, 1.0, 2.0, 3.0],
            y: vec![0.5, 1.5, 2.5, 3.0],
            u: vec![0.5, 5.0, 12.0, 45.0],
            v: vec![0.5, 0.0, 8.0, 30.0],
            color: Color::from_hex("#22252A").unwrap(),
            length_pt: 14.0,
            linewidth: 0.85,
            alpha: 1.0,
            label: Some("Wind".to_string()),
            zorder: 2,
            increments: None,
            flip_barb: None,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
        });
        ax.config.secondary_axes.push(SecondaryAxisSpec {
            side: Side::Top,
            tick_values: vec![0.0, 1.5, 3.0],
            tick_labels: vec!["0 m".into(), "1500 m".into(), "3000 m".into()],
            label: Some("Distance (m)".into()),
        });
        ax.config.secondary_axes.push(SecondaryAxisSpec {
            side: Side::Right,
            tick_values: vec![0.5, 1.5, 2.5],
            tick_labels: vec!["Low".into(), "Mid".into(), "High".into()],
            label: Some("Altitude".into()),
        });

        let mut inset_ax = AxesSpec::new(
            901,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        inset_ax.set_title("Zoom");
        inset_ax.add_line(
            vec![0.8, 1.2, 1.6, 2.2],
            vec![1.2, 1.8, 2.1, 2.6],
            None,
            &theme,
        );
        // Nested recursive inset
        let mut nested_ax = AxesSpec::new(
            902,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        nested_ax.add_line(vec![1.0, 1.5], vec![1.4, 2.0], None, &theme);
        inset_ax.insets.push(InsetSpec {
            bounds_frac: [0.55, 0.12, 0.38, 0.35],
            bounds_in_figure: false,
            is_figure_artist_overlay: false,
            is_positioned_axes: false,
            indicate_zoom: true,
            indicator_color: Color::from_hex("#c85a32").unwrap(),
            indicator_linewidth: None,
            indicator_facecolor: None,
            indicator_dashed: true,
            axes: Box::new(nested_ax),
        });

        ax.insets.push(InsetSpec {
            bounds_frac: [0.52, 0.50, 0.42, 0.42],
            bounds_in_figure: false,
            is_figure_artist_overlay: false,
            is_positioned_axes: false,
            indicate_zoom: true,
            indicator_color: Color::from_hex("#2b5b84").unwrap(),
            indicator_linewidth: None,
            indicator_facecolor: None,
            indicator_dashed: false,
            axes: Box::new(inset_ax),
        });
    }

    // Unstructured point cloud for TriColor + TriContour
    let pts_x: Vec<f64> = vec![0.0, 1.0, 2.0, 0.2, 1.1, 1.9, 0.5, 1.5, 1.0];
    let pts_y: Vec<f64> = vec![0.0, 0.1, 0.0, 1.0, 0.9, 1.1, 2.0, 2.0, 1.4];
    let pts_z: Vec<f64> = pts_x
        .iter()
        .zip(&pts_y)
        .map(|(&x, &y)| (x - 1.0).powi(2) + (y - 1.0).powi(2))
        .collect();

    // Subplot 1: TriColor (auto-Delaunay + mesh edges) + Bottom/Left SecondaryAxes
    if let Some(ax) = fig.axes_mut(1) {
        ax.set_title("TriColor (Delaunay)")
            .set_xlabel("X")
            .set_ylabel("Y");
        ax.add_series(SeriesSpec::TriColor {
            x: pts_x.clone(),
            y: pts_y.clone(),
            z: pts_z.clone(),
            triangles: None,
            colormap: "Viridis".to_string(),
            vmin: Some(0.0),
            vmax: Some(2.2),
            edgecolor: Some(Color::BLACK.with_alpha(0.35)),
            edgewidth: 0.4,
            alpha: 0.95,
            label: Some("Mesh".to_string()),
            zorder: 1,
        });
        ax.config.secondary_axes.push(SecondaryAxisSpec {
            side: Side::Bottom,
            tick_values: vec![0.0, 1.0, 2.0],
            tick_labels: vec!["West".into(), "Center".into(), "East".into()],
            label: Some("Sector".into()),
        });
        ax.config.secondary_axes.push(SecondaryAxisSpec {
            side: Side::Left,
            tick_values: vec![0.0, 1.0, 2.0],
            tick_labels: vec!["S".into(), "M".into(), "N".into()],
            label: Some("Band".into()),
        });
    }

    // Subplot 2: TriContour filled + line overlay
    if let Some(ax) = fig.axes_mut(2) {
        ax.set_title("TriContour (Filled + Lines)");
        ax.add_series(SeriesSpec::TriContour {
            x: pts_x.clone(),
            y: pts_y.clone(),
            z: pts_z.clone(),
            triangles: None,
            levels: vec![0.1, 0.5, 1.0, 1.5, 2.0],
            filled: true,
            colormap: "Plasma".to_string(),
            vmin: Some(0.0),
            vmax: Some(2.2),
            linewidth: 0.8,
            alpha: 0.9,
            label: None,
            zorder: 1,
        });
        ax.add_series(SeriesSpec::TriContour {
            x: pts_x,
            y: pts_y,
            z: pts_z,
            triangles: None,
            levels: vec![0.4, 0.9, 1.4],
            filled: false,
            colormap: "Greys".to_string(),
            vmin: Some(0.0),
            vmax: Some(2.2),
            linewidth: 0.9,
            alpha: 1.0,
            label: Some("Iso".to_string()),
            zorder: 2,
        });
    }

    // Subplot 3: Geo Orthographic + Globe3D with borders & rivers
    if let Some(ax) = fig.axes_mut(3) {
        ax.projection = AxesProjection::Globe3D {
            camera: Camera3D {
                elev_deg: 25.0,
                azim_deg: 15.0,
                ..Camera3D::default()
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::from_hex("#dcebf7").unwrap(),
            land_color: Color::from_hex("#e5e1d5").unwrap(),
            show_borders: true,
            show_rivers: true,
        };
        ax.set_title("Globe3D (Borders & Rivers)");
    }

    let pdf = render_pdf(&fig).expect("v0.3.0 full suite PDF should render");
    assert_valid_pdf(&pdf);

    // Also verify Geo Orthographic with borders, rivers, and 20-deg graticules
    let mut geo_fig = FigureSpec::subplots(1, 1);
    geo_fig.axes[0].projection = AxesProjection::Geo {
        projection: plotato_core::GeoProjection::Orthographic {
            center_lon: 0.0,
            center_lat: 20.0,
        },
        show_coastlines: true,
        show_graticules: true,
        ocean_color: Some(Color::from_hex("#dcebf7").unwrap()),
        land_color: Some(Color::from_hex("#ded8ca").unwrap()),
        show_borders: true,
        show_rivers: true,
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
    let geo_pdf = render_pdf(&geo_fig).expect("orthographic borders/rivers PDF should render");
    assert_valid_pdf(&geo_pdf);
}

#[test]
fn extra_titles_colorbar_extend_taylor_wcs_and_new_geo_projections_render() {
    use plotato_core::{
        ColorbarExtend, GeoProjection, GuideSpec, WcsBeamSpec, WcsOverlaySpec, WcsScalebarSpec,
        WcsSpec,
    };
    use plotato_style::{Color, LineStyle, MarkerShape, TextAlign};

    // 1. Extra titles + ColorbarExtend (Min, Max, Both) + horizontal Both
    let mut fig = FigureSpec::subplots(2, 2).with_suptitle("Wave 2 PDF Features");
    if let Some(ax0) = fig.axes_mut(0) {
        ax0.set_title("Center");
        ax0.config.ltitle = Some("LeftT".to_string());
        ax0.config.rtitle = Some("RightT".to_string());
        ax0.config.ultitle = Some("UL".to_string());
        ax0.config.uctitle = Some("UC".to_string());
        ax0.config.urtitle = Some("UR".to_string());
        ax0.config.lltitle = Some("LL".to_string());
        ax0.config.lctitle = Some("LC".to_string());
        ax0.config.lrtitle = Some("LR".to_string());
        ax0.add_series(SeriesSpec::Image {
            data: (0..16).map(|v| v as f64).collect(),
            nrows: 4,
            ncols: 4,
            extent: None,
            colormap: "Viridis".to_string(),
            vmin: Some(0.0),
            vmax: Some(15.0),
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
    }
    fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Axes(0),
        side: Side::Right,
        colormap: "Viridis".to_string(),
        vmin: 0.0,
        vmax: 15.0,
        label: Some("Both".to_string()),
        ticks: None,
        width_pt: None,
        pad_pt: None,
        extend: ColorbarExtend::Both,
        inset: None,
        norm: None,
        length_frac: None,
        draw_edges: false,
        reverse: false,
        tick_loc: None,
        locator: None,
        formatter: None,
        align: plotato_core::GuideAlign::Center,
        tick_len_pt: None,
        tick_dir: None,
        minor_ticks: false,
        label_loc: None,
        label_weight: None,
        label_rotation: None,
        extend_size_pt: None,
        extend_rect: false,
        label_size: None,
        tick_label_size: None,
        id: None,
    });
    fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Axes(0),
        side: Side::Bottom,
        colormap: "Fire".to_string(),
        vmin: 0.0,
        vmax: 1.0,
        label: Some("Min".to_string()),
        ticks: None,
        width_pt: None,
        pad_pt: None,
        extend: ColorbarExtend::Min,
        inset: None,
        norm: None,
        length_frac: None,
        draw_edges: false,
        reverse: false,
        tick_loc: None,
        locator: None,
        formatter: None,
        align: plotato_core::GuideAlign::Center,
        tick_len_pt: None,
        tick_dir: None,
        minor_ticks: false,
        label_loc: None,
        label_weight: None,
        label_rotation: None,
        extend_size_pt: None,
        extend_rect: false,
        label_size: None,
        tick_label_size: None,
        id: None,
    });

    // 2. Taylor quadrant 1 & quadrant 2
    if let Some(ax1) = fig.axes_mut(1) {
        ax1.projection = AxesProjection::Taylor {
            quadrant: 1,
            std_max: Some(1.6),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: Vec::new(),
            theta_unit: None,
            corr_label: None,
        };
        ax1.set_title("Taylor Q1");
        ax1.add_series(SeriesSpec::Scatter {
            x: vec![1.0, 0.8 * 0.9, 1.2 * 0.6],
            y: vec![0.0, 0.8 * (1.0_f64 - 0.81).sqrt(), 1.2 * 0.8],
            sizes: vec![24.0; 3],
            color: Color::from_hex("#c85a32").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Star,
            edgecolor: None,
            edgewidth: 0.5,
            alpha: 1.0,
            label: Some("Models".to_string()),
            zorder: 2,
            source_len: None,
            source_indices: None,
        });
        ax1.annotations.push(AnnotationSpec {
            text: "Ref".to_string(),
            x: 1.0,
            y: 0.05,
            in_axes_fraction: false,
            font_size: Some(7.5),
            color: None,
            align: TextAlign::Center,
            valign: Default::default(),
            font_weight: Default::default(),
            linespacing: None,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: None,
            bbox_pad: 0.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
            italic: false,
            clip_on: None,
            font_family: None,
        });
    }
    if let Some(ax2) = fig.axes_mut(2) {
        ax2.projection = AxesProjection::Taylor {
            quadrant: 2,
            std_max: None,
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: Vec::new(),
            theta_unit: None,
            corr_label: None,
        };
        ax2.set_title("Taylor Q2");
        ax2.add_series(SeriesSpec::Line {
            x: vec![-0.4, 0.2, 0.9],
            y: vec![0.8, 1.1, 0.5],
            label: None,
            color: Color::from_hex("#2b5b84").unwrap(),
            linewidth: 1.3,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::Circle,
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

    // 3. Full WCS with grid_linestyle, grid_linewidth, overlays, beam, scalebar
    if let Some(ax3) = fig.axes_mut(3) {
        let mut wcs = WcsSpec {
            grid_linestyle: "-.".to_string(),
            grid_linewidth: 0.85,
            beam: Some(WcsBeamSpec {
                major_deg: 0.15,
                minor_deg: 0.08,
                pa_deg: 35.0,
                corner: "bottom left".to_string(),
                facecolor_hex: None,
                edgecolor_hex: None,
                frame: true,
                pad_frac: 0.05,
            }),
            scalebar: Some(WcsScalebarSpec {
                length_deg: 0.5,
                label: None,
                corner: "bottom right".to_string(),
                color_hex: None,
                linewidth: 1.8,
                frame: true,
                pad_frac: 0.05,
            }),
            ..WcsSpec::default()
        };
        wcs.overlays.push(WcsOverlaySpec {
            frame: "GALACTIC".to_string(),
            show_grid: true,
            grid_color_hex: Some("#FFD166".to_string()),
            grid_alpha: 0.75,
            grid_linestyle: ":".to_string(),
            grid_linewidth: 0.7,
            spacing_lon_deg: None,
            spacing_lat_deg: None,
            formatter_lon: plotato_core::WcsTickFormat::DecimalDeg,
            formatter_lat: plotato_core::WcsTickFormat::DecimalDeg,
            show_top_ticks: true,
            show_right_ticks: true,
            label_lon: Some("GLON".to_string()),
            label_lat: Some("GLAT".to_string()),
        });
        ax3.projection = AxesProjection::Wcs(wcs);
        ax3.set_title("WCS Full");
        ax3.add_series(SeriesSpec::Image {
            data: (0..64 * 64).map(|v| (v % 32) as f64).collect(),
            nrows: 64,
            ncols: 64,
            extent: Some([-0.5, 255.5, -0.5, 255.5]),
            colormap: "Inferno".to_string(),
            vmin: None,
            vmax: None,
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
    }
    fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Axes(3),
        side: Side::Top,
        colormap: "Inferno".to_string(),
        vmin: 0.0,
        vmax: 31.0,
        label: None,
        ticks: None,
        width_pt: None,
        pad_pt: None,
        extend: ColorbarExtend::Max,
        inset: None,
        norm: None,
        length_frac: None,
        draw_edges: false,
        reverse: false,
        tick_loc: None,
        locator: None,
        formatter: None,
        align: plotato_core::GuideAlign::Center,
        tick_len_pt: None,
        tick_dir: None,
        minor_ticks: false,
        label_loc: None,
        label_weight: None,
        label_rotation: None,
        extend_size_pt: None,
        extend_rect: false,
        label_size: None,
        tick_label_size: None,
        id: None,
    });

    let pdf = render_pdf(&fig).expect("Wave 2 PDF features should render");
    assert_valid_pdf(&pdf);

    // 4. All 6 new GeoProjection variants
    for proj in [
        GeoProjection::Hammer,
        GeoProjection::Aitoff,
        GeoProjection::Sinusoidal,
        GeoProjection::EckertIV,
        GeoProjection::NorthPolarStereo { center_lon: 0.0 },
        GeoProjection::SouthPolarStereo { center_lon: 0.0 },
    ] {
        let mut gfig = FigureSpec::subplots(1, 1);
        gfig.axes[0].projection = AxesProjection::Geo {
            projection: proj,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_hex("#dcebf7").unwrap()),
            land_color: Some(Color::from_hex("#ded8ca").unwrap()),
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
        let gpdf = render_pdf(&gfig).expect("new GeoProjection variant PDF should render");
        assert_valid_pdf(&gpdf);
    }
}
