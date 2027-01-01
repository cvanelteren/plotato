use super::*;

#[test]
fn wave_b_new_scales_and_eight_geo_projections_pdf() {
    use plotato_core::{AxesProjection, GeoProjection, ScaleKind};

    let mut fig = FigureSpec::subplots(2, 3);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    fig.add_line(
        0,
        vec![0.02, 0.25, 0.5, 0.75, 0.98],
        vec![0.05, 0.3, 0.5, 0.7, 0.95],
        None,
    )
    .unwrap();
    fig.axes[0].config.xscale = ScaleKind::Logit;
    fig.axes[0].config.yscale = ScaleKind::Logit;

    fig.add_line(
        1,
        vec![-16.0, -4.0, 0.0, 4.0, 16.0],
        vec![0.0, 4.0, 9.0, 16.0, 25.0],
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

    fig.add_line(2, vec![1.0, 2.0, 5.0, 10.0], vec![1.0, 2.0, 4.0, 8.0], None)
        .unwrap();
    fig.axes[2].config.xscale = ScaleKind::Inverse;
    fig.axes[2].config.yscale = ScaleKind::Inverse;

    fig.add_line(3, vec![0.0, 1.0, 2.0], vec![-60.0, 0.0, 60.0], None)
        .unwrap();
    fig.axes[3].config.yscale = ScaleKind::SineLat;

    fig.add_line(4, vec![0.0, 1.0, 2.0], vec![-70.0, 0.0, 70.0], None)
        .unwrap();
    fig.axes[4].config.yscale = ScaleKind::MercatorLat { thresh: 85.0 };

    let pdf = render_pdf(&fig).expect("PDF with new ScaleKinds should render");
    assert_valid_pdf(&pdf);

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
        let gpdf = render_pdf(&gfig).expect("new GeoProjection PDF should render");
        assert_valid_pdf(&gpdf);
    }

    // Logicle biexponential scale PDF rendering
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
    let lpdf = render_pdf(&lfig).expect("PDF with Logicle scale should render");
    assert_valid_pdf(&lpdf);
}

#[test]
fn wave2_scales_norms_custom_cmap_per_axis_legend_annotations_and_geo_overlays_pdf() {
    use plotato_core::{
        AxesProjection, ColorNorm, ColorbarExtend, GeoProjection, GuideSpec, GuideTarget,
        LegendEntry, LegendLocation, LegendSwatchKind, ScaleKind, ThemeOverride,
    };
    use plotato_style::TickDirection;

    let mut fig = FigureSpec::subplots(2, 3);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    // Custom colormap & effective theme override
    fig.custom_colormaps.insert(
        "MyCustom".to_string(),
        vec![
            [30, 60, 140, 255],
            [80, 180, 200, 255],
            [240, 210, 80, 255],
            [210, 60, 50, 255],
        ],
    );
    fig.theme_override = Some(ThemeOverride {
        axes_facecolor: Some(Color::from_hex("#FAFAFC").unwrap()),
        axes_grid: Some(true),
        tick_direction: Some(TickDirection::InOut),
        ..Default::default()
    });

    // 0: New ScaleKinds (Symlog with linscale, Exp, Cutoff, Asinh) + per-axis formatting + styled Annotation
    fig.add_line(
        0,
        vec![-10.0, -1.0, 0.0, 1.0, 10.0],
        vec![-5.0, -0.5, 0.0, 0.5, 5.0],
        Some("Curve"),
    )
    .unwrap();
    if let Some(ax0) = fig.axes_mut(0) {
        ax0.config.xscale = ScaleKind::Symlog {
            linthresh: 1.0,
            linscale: 0.5,
            base: 10.0,
        };
        ax0.config.yscale = ScaleKind::Asinh { linear_width: 0.5 };
        ax0.config.grid_minor_x = Some(true);
        ax0.config.grid_minor_y = Some(true);
        ax0.config.tick_rotation_x = 30.0;
        ax0.config.tick_rotation_y = 45.0;
        ax0.config.tick_label_size_x = Some(7.5);
        ax0.config.tick_label_size_y = Some(7.5);
        ax0.config.tick_dir_x = Some(TickDirection::In);
        ax0.config.tick_dir_y = Some(TickDirection::Out);
        ax0.config.x_tick_loc = Some(Side::Top);
        ax0.config.y_tick_loc = Some(Side::Right);
        ax0.config.x_bounds = Some((-8.0, 8.0));
        ax0.config.y_bounds = Some((-4.0, 4.0));
        ax0.add_annotation(AnnotationSpec {
            text: "Styled Note".to_string(),
            x: 0.5,
            y: 0.5,
            color: Some(Color::from_hex("#1E293B").unwrap()),
            font_size: Some(8.5),
            align: TextAlign::Center,
            valign: Default::default(),
            font_weight: Default::default(),
            linespacing: None,
            in_axes_fraction: true,
            rotation_deg: 15.0,
            border_color: Some(Color::WHITE),
            border_width: 1.2,
            bbox_facecolor: Some(Color::from_hex("#FEF3C7").unwrap()),
            bbox_edgecolor: Some(Color::from_hex("#D97706").unwrap()),
            bbox_pad: 2.5,
            bbox_radius_pt: None,
            bbox_linewidth: None,
            italic: false,
            clip_on: None,
            font_family: None,
        });
    }

    // 1: Exp + Cutoff scales + zero/center spines + custom legend items
    fig.add_line(
        1,
        vec![0.5, 1.0, 2.0, 3.0],
        vec![-1.0, 0.0, 1.0, 2.0],
        Some("ExpCut"),
    )
    .unwrap();
    if let Some(ax1) = fig.axes_mut(1) {
        ax1.config.xscale = ScaleKind::Exp {
            a: 2.0,
            b: 1.0,
            c: 1.0,
            inverse: false,
        };
        ax1.config.yscale = ScaleKind::Cutoff {
            thresholds: vec![0.0, 1.0],
            scales: vec![1.0, 2.0, 0.5],
        };
        ax1.config.x_spine_loc = Some("zero".to_string());
        ax1.config.y_spine_loc = Some("center".to_string());
    }
    fig.guides.push(GuideSpec::Legend {
        target: GuideTarget::Axes(1),
        loc: LegendLocation::UpperLeft,
        entries: vec![
            LegendEntry {
                label: "Markers".to_string(),
                color: Color::from_hex("#2563EB").unwrap(),
                kind: LegendSwatchKind::Marker {
                    marker: MarkerShape::Diamond,
                },
                markersize: Some(6.0),
                edgecolor: Some(Color::BLACK),
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            },
            LegendEntry {
                label: "Hatched".to_string(),
                color: Color::from_hex("#10B981").unwrap(),
                kind: LegendSwatchKind::Patch,
                markersize: None,
                edgecolor: Some(Color::from_hex("#065F46").unwrap()),
                hatch: Some(HatchPattern::Slash),
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            },
        ],
        title: Some("Custom".to_string()),
        ncols: None,
        frameon: Some(true),
        fontsize: Some(7.5),
        order: None,
        center: false,
        alphabetize: false,
        reverse: false,
        facecolor: Some(Color::from_hex("#F8FAFC").unwrap()),
        edgecolor: Some(Color::from_hex("#475569").unwrap()),
        frame_alpha: Some(0.9),
        align: plotato_core::GuideAlign::Center,
        fancybox: None,
        shadow: false,
        columnspacing_pt: None,
        pad_pt: None,
        borderpad_pt: None,
        handlelength_pt: None,
        handletextpad_pt: None,
        labelspacing_pt: None,
        bbox_to_anchor: None,
        bbox_to_anchor_size: None,
        label_color: None,
        title_color: None,
        id: None,
    });

    // 2: ColorNorm::Discrete + custom colormap + reversed colorbar with draw_edges & tick_loc
    if let Some(ax2) = fig.axes_mut(2) {
        ax2.config.color_norm = ColorNorm::Discrete {
            boundaries: vec![0.0, 2.0, 5.0, 10.0, 20.0],
            inner: Box::new(ColorNorm::Linear),
            inner_vmin: None,
            inner_vmax: None,
            descending: false,
        };
        ax2.add_series(SeriesSpec::Image {
            data: (0..16).map(|i| i as f64 * 1.25).collect(),
            nrows: 4,
            ncols: 4,
            extent: Some([0.0, 4.0, 0.0, 4.0]),
            colormap: "MyCustom".to_string(),
            vmin: Some(0.0),
            vmax: Some(20.0),
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
    }
    fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Axes(2),
        side: Side::Right,
        colormap: "MyCustom_r".to_string(),
        vmin: 0.0,
        vmax: 20.0,
        label: Some("Discrete".to_string()),
        ticks: None,
        width_pt: None,
        pad_pt: None,
        extend: ColorbarExtend::Both,
        inset: None,
        norm: Some(ColorNorm::Discrete {
            boundaries: vec![0.0, 2.0, 5.0, 10.0, 20.0],
            inner: Box::new(ColorNorm::Linear),
            inner_vmin: None,
            inner_vmax: None,
            descending: false,
        }),
        length_frac: Some(0.85),
        draw_edges: true,
        reverse: true,
        tick_loc: Some(Side::Left),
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

    // 3: ColorNorm::SymLog + Diverging + Segmented + Power
    if let Some(ax3) = fig.axes_mut(3) {
        ax3.config.color_norm = ColorNorm::Diverging {
            vcenter: 0.0,
            fair: true,
        };
        ax3.add_series(SeriesSpec::Image {
            data: vec![-2.0, -1.0, 0.0, 4.0],
            nrows: 2,
            ncols: 2,
            extent: Some([0.0, 2.0, 0.0, 2.0]),
            colormap: "Viridis".to_string(),
            vmin: Some(-2.0),
            vmax: Some(4.0),
            origin_lower: true,
            interpolation: Interpolation::Bilinear,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
    }
    fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Axes(3),
        side: Side::Bottom,
        colormap: "Viridis".to_string(),
        vmin: -10.0,
        vmax: 10.0,
        label: Some("SymLog".to_string()),
        ticks: None,
        width_pt: None,
        pad_pt: None,
        extend: ColorbarExtend::Neither,
        inset: None,
        norm: Some(ColorNorm::SymLog {
            linthresh: 1.0,
            linscale: 1.0,
            base: 10.0,
        }),
        length_frac: None,
        draw_edges: false,
        reverse: false,
        tick_loc: Some(Side::Top),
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

    // 4: Geo Robinson with Image + QuadMesh + Contour (filled + lines) across antimeridian
    if let Some(ax4) = fig.axes_mut(4) {
        ax4.projection = AxesProjection::Geo {
            projection: GeoProjection::Robinson,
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
        ax4.config.color_norm = ColorNorm::Segmented(vec![0.0, 0.2, 0.7, 1.0]);
        ax4.add_series(SeriesSpec::Image {
            data: (0..18 * 36).map(|k| ((k % 36) as f64) / 35.0).collect(),
            nrows: 18,
            ncols: 36,
            extent: Some([0.0, 360.0, -90.0, 90.0]),
            colormap: "MyCustom".to_string(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: 0.75,
            label: None,
            zorder: 1,
        });
        ax4.add_series(SeriesSpec::QuadMesh {
            x_edges: vec![-180.0, -90.0, 0.0, 90.0, 180.0],
            y_edges: vec![-60.0, 0.0, 60.0],
            z: vec![0.1, 0.3, 0.6, 0.9, 0.2, 0.5, 0.7, 0.8],
            nrows: 2,
            ncols: 4,
            colormap: "Viridis".to_string(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            alpha: 0.5,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: 2,
        });
    }

    // 5: Geo Orthographic with Contour (filled + line) + Power ColorNorm
    if let Some(ax5) = fig.axes_mut(5) {
        ax5.projection = AxesProjection::Geo {
            projection: GeoProjection::Orthographic {
                center_lon: -30.0,
                center_lat: 20.0,
            },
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
        ax5.config.color_norm = ColorNorm::Power { gamma: 0.7 };
        let nx = 12usize;
        let ny = 9usize;
        let xs: Vec<f64> = (0..nx)
            .map(|i| -180.0 + 360.0 * i as f64 / (nx - 1) as f64)
            .collect();
        let ys: Vec<f64> = (0..ny)
            .map(|j| -80.0 + 160.0 * j as f64 / (ny - 1) as f64)
            .collect();
        let mut zs = Vec::with_capacity(nx * ny);
        for &lat in &ys {
            for &lon in &xs {
                zs.push((lon.to_radians().cos() * lat.to_radians().cos()).abs());
            }
        }
        ax5.add_series(SeriesSpec::Contour {
            x: xs.clone(),
            y: ys.clone(),
            z: zs.clone(),
            nrows: ny,
            ncols: nx,
            levels: Vec::new(),
            filled: true,
            extend: plotato_core::ColorbarExtend::Neither,
            colormap: "Fire".to_string(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            linewidth: 0.8,
            linewidths: None,
            linestyles: None,
            alpha: 0.65,
            label: None,
            zorder: 1,
        });
        ax5.add_series(SeriesSpec::Contour {
            x: xs,
            y: ys,
            z: zs,
            nrows: ny,
            ncols: nx,
            levels: vec![0.25, 0.5, 0.75],
            filled: false,
            extend: plotato_core::ColorbarExtend::Neither,
            colormap: "Viridis".to_string(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            linewidth: 0.9,
            linewidths: None,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder: 2,
        });
    }

    let pdf = render_pdf(&fig).expect("Wave 2 comprehensive PDF should render");
    assert_valid_pdf(&pdf);
}
