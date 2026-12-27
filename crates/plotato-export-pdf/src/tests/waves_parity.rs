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
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder: 2,
        });
    }

    let pdf = render_pdf(&fig).expect("Wave 2 comprehensive PDF should render");
    assert_valid_pdf(&pdf);
}

#[test]
fn tier2_regional_geo_polar_sector_taylor_q3_q4_and_locators_pdf() {
    use plotato_core::{
        AxesProjection, ColorbarExtend, FormatterSpec, GeoProjection, GuideSpec, GuideTarget,
        LocatorSpec, PolarConfig,
    };

    let mut fig = FigureSpec::subplots(2, 3).with_suptitle("Tier 2 PDF Suite");
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    // 0: Regional Geo with labels, DMS, lakes, custom colors, rectangular boundary
    if let Some(ax0) = fig.axes_mut(0) {
        ax0.projection = AxesProjection::Geo {
            projection: GeoProjection::LambertConformal {
                center_lon: -95.0,
                center_lat: 39.0,
                std_parallels: (33.0, 45.0),
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_rgba8(210, 230, 245, 255)),
            land_color: Some(Color::from_rgba8(240, 236, 224, 255)),
            show_borders: true,
            show_rivers: true,
            center_lon: -95.0,
            lonlim: Some((-130.0, -60.0)),
            latlim: Some((20.0, 55.0)),
            boundinglat: None,
            lon_step: Some(15.0),
            lat_step: Some(10.0),
            show_labels: true,
            show_lon_labels: Some(true),
            show_lat_labels: Some(true),
            dms: true,
            show_lakes: true,
            round_boundary: false,
            show_minor_graticules: Some(true),
            coast_color: Some(Color::BLACK),
            border_color: Some(Color::from_rgba8(120, 120, 120, 255)),
            river_color: Some(Color::from_rgba8(40, 110, 180, 255)),
            lake_color: Some(Color::from_rgba8(150, 195, 230, 255)),
            show_innerborders: false,
            innerborders_color: None,
            lon_label_sides: None,
            lat_label_sides: None,
            rotate_labels: false,
            lon_lines: None,
            lat_lines: None,
        };
        ax0.set_title("North America Regional + Lakes");
        ax0.add_series(SeriesSpec::Scatter {
            x: vec![-122.4, -87.6, -74.0],
            y: vec![37.8, 41.9, 40.7],
            sizes: vec![24.0; 3],
            color: Color::from_hex("#c85a32").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.5,
            alpha: 1.0,
            label: None,
            zorder: 3,
            source_len: None,
            source_indices: None,
        });
    }

    // 1: NorthPolarStereo with boundinglat + round boundary + rim labels
    if let Some(ax1) = fig.axes_mut(1) {
        ax1.projection = AxesProjection::Geo {
            projection: GeoProjection::NorthPolarStereo { center_lon: 0.0 },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_rgba8(218, 235, 248, 255)),
            land_color: Some(Color::from_rgba8(232, 228, 218, 255)),
            show_borders: false,
            show_rivers: false,
            center_lon: 0.0,
            lonlim: None,
            latlim: None,
            boundinglat: Some(60.0),
            lon_step: Some(45.0),
            lat_step: Some(10.0),
            show_labels: false,
            show_lon_labels: Some(true),
            show_lat_labels: Some(false),
            dms: false,
            show_lakes: true,
            round_boundary: true,
            show_minor_graticules: Some(false),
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
        ax1.set_title("Arctic Round Polar");
    }

    // 2: Polar sector/compass with PolarConfig
    if let Some(ax2) = fig.axes_mut(2) {
        ax2.projection = AxesProjection::Polar;
        ax2.config.polar = PolarConfig {
            theta0_deg: 90.0,
            theta_dir: -1.0,
            thetalim: Some((0.0, 180.0)),
            r0: Some(-10.0),
            r_label_pos_deg: 45.0,
            show_r_border: false,
            r_scale_log: false,
            theta_step_deg: Some(30.0),
            theta_label: Some("Azimuth".to_string()),
            r_label: Some("Gain (dB)".to_string()),
        };
        ax2.set_title("Polar Compass Sector");
        ax2.add_series(SeriesSpec::Line {
            x: (0..=18).map(|k| (k as f64 * 10.0).to_radians()).collect(),
            y: (0..=18)
                .map(|k| -8.0 + 16.0 * (k as f64 * 10.0).to_radians().sin())
                .collect(),
            label: None,
            color: Color::from_hex("#2b5b84").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 0.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 2,
            bounds_override: None,
            exclude_from_bounds: false,
        });
    }

    // 3: Polar log-radius + annular offset (ylim > r0) + border
    if let Some(ax3) = fig.axes_mut(3) {
        ax3.projection = AxesProjection::Polar;
        ax3.config.ylim = Some((2.0, 100.0));
        ax3.config.polar = PolarConfig {
            theta0_deg: 0.0,
            theta_dir: 1.0,
            thetalim: None,
            r0: Some(1.0),
            r_label_pos_deg: 30.0,
            show_r_border: true,
            r_scale_log: true,
            theta_step_deg: Some(60.0),
            theta_label: Some("Theta".to_string()),
            r_label: Some("Log R".to_string()),
        };
        ax3.set_title("Polar Log Annulus");
        ax3.add_series(SeriesSpec::Line {
            x: (0..=24).map(|k| (k as f64 * 15.0).to_radians()).collect(),
            y: (0..=24).map(|k| 3.0 + 3.5 * k as f64).collect(),
            label: None,
            color: Color::from_hex("#c85a32").unwrap(),
            linewidth: 1.4,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::Circle,
            markersize: 3.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 2,
            bounds_override: None,
            exclude_from_bounds: false,
        });
    }

    // 4: Taylor Q3 with theta_unit = "deg", custom corr_ticks & corr_label
    if let Some(ax4) = fig.axes_mut(4) {
        ax4.projection = AxesProjection::Taylor {
            quadrant: 3,
            std_max: Some(1.8),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: vec![0.0, 0.5, 0.866, 1.0, -0.5, -1.0],
            theta_unit: Some("deg".to_string()),
            corr_label: Some("Phase Angle (deg)".to_string()),
        };
        ax4.set_title("Taylor Q3 (deg)");
        ax4.add_series(SeriesSpec::Scatter {
            x: vec![0.8, -0.6, -0.5],
            y: vec![0.6, 0.8, -0.7],
            sizes: vec![20.0; 3],
            color: Color::from_hex("#2a7b76").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.5,
            alpha: 1.0,
            label: None,
            zorder: 2,
            source_len: None,
            source_indices: None,
        });
    }

    // 5: Taylor Q4 with theta_unit = "rad" + declarative Locator/Formatter on separate figure too
    if let Some(ax5) = fig.axes_mut(5) {
        ax5.projection = AxesProjection::Taylor {
            quadrant: 4,
            std_max: Some(2.0),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: vec![0.0, 0.5, 0.8, 0.95],
            theta_unit: Some("rad".to_string()),
            corr_label: Some("Correlation (rad)".to_string()),
        };
        ax5.set_title("Taylor Q4 (rad)");
        ax5.add_series(SeriesSpec::Scatter {
            x: vec![1.0, -0.9, 0.7],
            y: vec![0.5, -0.6, -0.8],
            sizes: vec![22.0; 3],
            color: Color::from_hex("#7b3294").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Diamond,
            edgecolor: None,
            edgewidth: 0.5,
            alpha: 1.0,
            label: None,
            zorder: 2,
            source_len: None,
            source_indices: None,
        });
    }

    let pdf = render_pdf(&fig).expect("Tier 2 Geo/Polar/Taylor PDF should render");
    assert_valid_pdf(&pdf);

    // Also test shifted Robinson (center_lon = 180) + declarative LocatorSpec/FormatterSpec
    let mut fig2 = FigureSpec::subplots(1, 2);
    fig2.grid.share_x = plotato_core::ShareMode::None;
    fig2.grid.share_y = plotato_core::ShareMode::None;
    fig2.axes[0].projection = AxesProjection::Geo {
        projection: GeoProjection::Robinson,
        show_coastlines: true,
        show_graticules: true,
        ocean_color: Some(Color::from_rgba8(218, 235, 248, 255)),
        land_color: Some(Color::from_rgba8(230, 224, 212, 255)),
        show_borders: false,
        show_rivers: false,
        center_lon: 180.0,
        lonlim: None,
        latlim: None,
        boundinglat: None,
        lon_step: Some(60.0),
        lat_step: Some(30.0),
        show_labels: true,
        show_lon_labels: None,
        show_lat_labels: None,
        dms: false,
        show_lakes: true,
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
    fig2.add_line(1, vec![0.0, 0.5, 1.0], vec![0.0, 50.0, 100.0], None)
        .unwrap();
    fig2.axes[1].config.xlim = Some((0.0, 1.0));
    fig2.axes[1].config.ylim = Some((0.0, 100.0));
    fig2.axes[1].config.x_locator = Some(LocatorSpec::Multiple {
        base: 0.25,
        offset: 0.0,
    });
    fig2.axes[1].config.x_formatter = Some(FormatterSpec::Percent {
        xmax: 1.0,
        decimals: Some(0),
        symbol: "%".to_string(),
    });
    fig2.axes[1].config.y_locator = Some(LocatorSpec::Linear { numticks: 5 });
    fig2.axes[1].config.y_formatter = Some(FormatterSpec::Simple {
        precision: Some(1),
        zerotrim: false,
        prefix: String::new(),
        suffix: " K".to_string(),
    });
    fig2.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Axes(1),
        side: Side::Right,
        colormap: "Viridis".to_string(),
        vmin: 0.0,
        vmax: 1.0,
        label: Some("Ratio".to_string()),
        ticks: None,
        width_pt: None,
        pad_pt: None,
        extend: ColorbarExtend::Neither,
        inset: None,
        norm: None,
        length_frac: None,
        draw_edges: false,
        reverse: false,
        tick_loc: None,
        locator: Some(LocatorSpec::Linear { numticks: 3 }),
        formatter: Some(FormatterSpec::Percent {
            xmax: 1.0,
            decimals: Some(0),
            symbol: "%".to_string(),
        }),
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

    let pdf2 = render_pdf(&fig2).expect("Shifted Geo + Locator/Formatter PDF should render");
    assert_valid_pdf(&pdf2);
}

#[test]
fn visual_parity_five_fixes_pdf() {
    use plotato_core::{
        AbcConfig, AbcLocation, AxesProjection, AxesSpec, GridCell, InsetSpec, PolarConfig,
        SeriesSpec,
    };
    use plotato_geo::GeoProjection;
    use plotato_style::Theme;

    let theme = Theme::ultraplot();
    let mut fig = FigureSpec::subplots(2, 2);
    fig.size_in = Some((7.0, 5.0));
    fig.abc = Some(AbcConfig {
        style: "a.".into(),
        loc: AbcLocation::UpperLeftInner,
    });

    let accent = Color::from_hex("#1234aa").unwrap();
    let ind_fc = Color::from_rgba8(0xee, 0xdd, 0x33, 100);
    let geo_col = Color::from_hex("#aa2255").unwrap();
    let polar_col = Color::from_hex("#227744").unwrap();

    // 0: Cartesian 4-spine color= + inner abc white halo + styled inset
    {
        let cell = GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        };
        let mut inset_ax = AxesSpec::new(201, cell);
        inset_ax.add_line(vec![1.0, 2.0], vec![1.0, 2.0], None, &theme);

        let ax0 = fig.axes_mut(0).unwrap();
        ax0.config.x_color = Some(accent);
        ax0.config.y_color = Some(accent);
        ax0.add_line(vec![0.0, 3.0], vec![0.0, 3.0], None, &theme);
        ax0.insets.push(InsetSpec {
            bounds_frac: [0.55, 0.55, 0.35, 0.35],
            bounds_in_figure: false,
            is_figure_artist_overlay: false,
            is_positioned_axes: false,
            indicate_zoom: true,
            indicator_color: Color::from_hex("#cc4411").unwrap(),
            indicator_linewidth: Some(1.6),
            indicator_facecolor: Some(ind_fc),
            indicator_dashed: false,
            axes: Box::new(inset_ax),
        });
    }

    // 1: Geo border & tick labels honoring x_color/y_color
    {
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.projection = AxesProjection::Geo {
            projection: GeoProjection::PlateCarree,
            center_lon: 0.0,
            show_coastlines: true,
            ocean_color: None,
            land_color: None,
            show_graticules: true,
            show_borders: false,
            show_rivers: false,
            show_labels: true,
            lon_step: Some(60.0),
            lat_step: Some(30.0),
            lonlim: None,
            latlim: None,
            boundinglat: None,
            show_lon_labels: Some(true),
            show_lat_labels: Some(true),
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
        ax1.config.x_color = Some(geo_col);
        ax1.config.y_color = Some(geo_col);
    }

    // 2: Polar annular hole (r0 < r_min) + x_color/y_color + small-radius thinning
    {
        let ax2 = fig.axes_mut(2).unwrap();
        ax2.projection = AxesProjection::Polar;
        ax2.config.ylim = Some((0.0, 20.0));
        ax2.config.x_color = Some(polar_col);
        ax2.config.y_color = Some(polar_col);
        ax2.config.polar = PolarConfig {
            r0: Some(-10.0),
            r_label: Some("R".into()),
            ..PolarConfig::default()
        };
        ax2.add_line(
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            vec![0.0, 5.0, 10.0, 15.0, 18.0, 20.0],
            None,
            &theme,
        );
    }

    // 3: contourf out-of-range band fill clamping
    {
        let ax3 = fig.axes_mut(3).unwrap();
        let x = vec![0.0, 1.0, 2.0, 3.0];
        let y = vec![0.0, 1.0, 2.0, 3.0];
        let mut z = Vec::with_capacity(16);
        for r in 0..4 {
            for c in 0..4 {
                z.push(-1.0 + (r * 4 + c) as f64 * (3.0 / 15.0));
            }
        }
        ax3.add_series(SeriesSpec::Contour {
            x,
            y,
            z,
            nrows: 4,
            ncols: 4,
            levels: vec![0.25, 0.5, 0.75],
            filled: true,
            extend: plotato_core::ColorbarExtend::Both,
            colormap: "Viridis".into(),
            vmin: Some(0.25),
            vmax: Some(0.75),
            linewidth: 0.8,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
    }

    let pdf = render_pdf(&fig).expect("visual parity 5-fix PDF should render");
    assert_valid_pdf(&pdf);
}

#[test]
fn pdf_zoomed_huge_hatched_patch_is_clamped_and_fast() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 10.0], vec![0.0, 10.0], None)
        .unwrap();
    let ax = fig.axes_mut(0).unwrap();
    ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
    // Huge zoomed patches spanning 2e7 in data coords while zoomed into [0, 10]
    ax.add_patch(plotato_core::PatchSpec::Rect {
        x: -1.0e7,
        y: -1.0e7,
        width: 2.0e7,
        height: 2.0e7,
        facecolor: Color::from_hex("#DBEAFE").unwrap(),
        edgecolor: Some(Color::from_hex("#1D4ED8").unwrap()),
        edgewidth: 0.8,
        alpha: 0.6,
        hatch: HatchPattern::Slash,
        zorder: None,
    });
    ax.add_patch(plotato_core::PatchSpec::Rect {
        x: -5.0e6,
        y: -5.0e6,
        width: 1.0e7,
        height: 1.0e7,
        facecolor: Color::from_hex("#DCFCE7").unwrap(),
        edgecolor: Some(Color::from_hex("#15803D").unwrap()),
        edgewidth: 0.8,
        alpha: 0.5,
        hatch: HatchPattern::Dots,
        zorder: None,
    });
    ax.add_patch(plotato_core::PatchSpec::Polygon {
        points: vec![
            [-1.0e7, -1.0e7],
            [1.0e7, -1.0e7],
            [1.0e7, 1.0e7],
            [-1.0e7, 1.0e7],
        ],
        facecolor: Color::from_hex("#FEF3C7").unwrap(),
        edgecolor: Some(Color::from_hex("#B45309").unwrap()),
        edgewidth: 0.8,
        alpha: 0.4,
        hatch: HatchPattern::Cross,
        zorder: None,
        exclude_from_bounds: false,
    });

    let t0 = std::time::Instant::now();
    let pdf = render_pdf(&fig).expect("zoomed huge hatched patch PDF should render");
    let elapsed = t0.elapsed();
    assert_valid_pdf(&pdf);
    assert!(
        elapsed.as_secs_f64() < 5.0,
        "zoomed huge hatched patch took too long: {elapsed:?}"
    );
    assert!(
        pdf.len() < 500_000,
        "zoomed huge hatched patch PDF unexpectedly bloated: {} bytes",
        pdf.len()
    );
}

#[test]
fn pdf_rotated_annotation_matches_svg_and_wgpu_orientation() {
    let tf = font::annotation_rotation_transform(30.0, 120.0, 80.0)
        .expect("30 deg rotation should produce transform");
    let expected = krilla::geom::Transform::from_rotate_at(30.0, 120.0, 80.0);
    assert_eq!(tf, expected);
    // Verify it is NOT the negated (-30 deg) rotation transform
    let negated = krilla::geom::Transform::from_rotate_at(-30.0, 120.0, 80.0);
    assert_ne!(tf, negated);

    // Also verify end-to-end PDF generation with a rotated annotation renders cleanly
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    fig.axes_mut(0).unwrap().add_annotation(AnnotationSpec {
        text: "Rotated 30".to_string(),
        x: 0.5,
        y: 0.5,
        color: Some(Color::BLACK),
        font_size: Some(10.0),
        align: TextAlign::Center,
        valign: Default::default(),
        font_weight: Default::default(),
        linespacing: None,
        in_axes_fraction: true,
        rotation_deg: 30.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: None,
        bbox_edgecolor: None,
        bbox_pad: 0.0,
        bbox_radius_pt: None,
        bbox_linewidth: None,
        italic: false,
        clip_on: None,
    });
    let pdf = render_pdf(&fig).expect("rotated annotation PDF should render");
    assert_valid_pdf(&pdf);
}

#[test]
fn contourf_extend_modes_cartesian_and_geo_pdf() {
    use plotato_core::ColorbarExtend;
    use plotato_geo::GeoProjection;

    let make_fig = |geo: bool, z: Vec<f64>, extend: ColorbarExtend| -> FigureSpec {
        let mut fig = FigureSpec::subplots(1, 1);
        let (x, y) = if geo {
            fig.axes[0].projection = AxesProjection::Geo {
                projection: GeoProjection::PlateCarree,
                show_coastlines: false,
                show_graticules: false,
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
                round_boundary: false,
                show_minor_graticules: Some(false),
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
            (
                vec![-90.0, -30.0, 30.0, 90.0],
                vec![-45.0, -15.0, 15.0, 45.0],
            )
        } else {
            (vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 1.0, 2.0, 3.0])
        };
        fig.axes[0].add_series(SeriesSpec::Contour {
            x,
            y,
            z,
            nrows: 4,
            ncols: 4,
            levels: vec![0.25, 0.5, 0.75],
            filled: true,
            extend,
            colormap: "Viridis".into(),
            vmin: Some(0.25),
            vmax: Some(0.75),
            linewidth: 0.8,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        fig
    };

    let mixed_z: Vec<f64> = (0..16).map(|i| -1.0 + i as f64 * (3.0 / 15.0)).collect();
    let all_under_z = vec![-2.0; 16];
    let all_over_z = vec![2.0; 16];

    for geo in [false, true] {
        let tag = if geo { "geo" } else { "cartesian" };

        // Mixed data spanning below, inside, and above levels: all 4 modes render distinct PDFs
        let p_neither =
            render_pdf(&make_fig(geo, mixed_z.clone(), ColorbarExtend::Neither)).unwrap();
        let p_min = render_pdf(&make_fig(geo, mixed_z.clone(), ColorbarExtend::Min)).unwrap();
        let p_max = render_pdf(&make_fig(geo, mixed_z.clone(), ColorbarExtend::Max)).unwrap();
        let p_both = render_pdf(&make_fig(geo, mixed_z.clone(), ColorbarExtend::Both)).unwrap();
        for p in [&p_neither, &p_min, &p_max, &p_both] {
            assert_valid_pdf(p);
        }
        assert_ne!(p_neither, p_min, "{tag}: Min must differ from Neither");
        assert_ne!(p_neither, p_max, "{tag}: Max must differ from Neither");
        assert_ne!(p_min, p_both, "{tag}: Both must differ from Min");
        assert_ne!(p_max, p_both, "{tag}: Both must differ from Max");

        // All values strictly under levels[0]: Neither == Max (unfilled), Min == Both (filled)
        let u_neither =
            render_pdf(&make_fig(geo, all_under_z.clone(), ColorbarExtend::Neither)).unwrap();
        let u_min = render_pdf(&make_fig(geo, all_under_z.clone(), ColorbarExtend::Min)).unwrap();
        let u_max = render_pdf(&make_fig(geo, all_under_z.clone(), ColorbarExtend::Max)).unwrap();
        let u_both = render_pdf(&make_fig(geo, all_under_z.clone(), ColorbarExtend::Both)).unwrap();
        assert_eq!(
            u_neither, u_max,
            "{tag}: under-only Neither and Max must both leave region unfilled"
        );
        assert_eq!(u_min, u_both, "{tag}: under-only Min and Both must match");
        assert_ne!(
            u_neither, u_min,
            "{tag}: under-only Min must paint under-range region"
        );

        // All values strictly over levels[last]: Neither == Min (unfilled), Max == Both (filled)
        let o_neither =
            render_pdf(&make_fig(geo, all_over_z.clone(), ColorbarExtend::Neither)).unwrap();
        let o_min = render_pdf(&make_fig(geo, all_over_z.clone(), ColorbarExtend::Min)).unwrap();
        let o_max = render_pdf(&make_fig(geo, all_over_z.clone(), ColorbarExtend::Max)).unwrap();
        let o_both = render_pdf(&make_fig(geo, all_over_z.clone(), ColorbarExtend::Both)).unwrap();
        assert_eq!(
            o_neither, o_min,
            "{tag}: over-only Neither and Min must both leave region unfilled"
        );
        assert_eq!(o_max, o_both, "{tag}: over-only Max and Both must match");
        assert_ne!(
            o_neither, o_max,
            "{tag}: over-only Max must paint over-range region"
        );
    }
}

#[test]
fn issues_94_95_96_log_ticks_ccw_rotation_and_unclipped_outside_annotation_pdf() {
    // Issue #94: default log-scale ticks emit superscripts in PDF layout/export
    let mut log_fig = FigureSpec::subplots(1, 1);
    log_fig.size_in = Some((4.0, 3.0));
    log_fig
        .add_line(0, vec![1e2, 1e4, 1e6], vec![1e-1, 1e-2, 1e-4], None)
        .unwrap();
    {
        let ax = log_fig.axes_mut(0).unwrap();
        ax.config.xscale = ScaleKind::Log { base: 10.0 };
        ax.config.yscale = ScaleKind::Log { base: 10.0 };
        ax.config.xlim = Some((1e2, 1e6));
        ax.config.ylim = Some((1e-4, 1.0));
    }
    let log_layout = plotato_layout::solve_layout(&log_fig).unwrap();
    let x_labels: Vec<&str> = log_layout.axes[0]
        .x_ticks
        .major
        .iter()
        .map(|t| t.label.as_str())
        .collect();
    let y_labels: Vec<&str> = log_layout.axes[0]
        .y_ticks
        .major
        .iter()
        .map(|t| t.label.as_str())
        .collect();
    assert!(x_labels.contains(&"10⁴"), "x_labels={x_labels:?}");
    assert!(x_labels.contains(&"10⁶"), "x_labels={x_labels:?}");
    assert!(y_labels.contains(&"10⁻³"), "y_labels={y_labels:?}");
    assert!(y_labels.contains(&"10⁻⁴"), "y_labels={y_labels:?}");
    assert!(
        x_labels
            .iter()
            .chain(y_labels.iter())
            .all(|l| !l.contains('^')),
        "no bare caret allowed: x={x_labels:?} y={y_labels:?}"
    );
    let log_pdf = render_pdf(&log_fig).unwrap();
    assert_valid_pdf(&log_pdf);

    // Issue #96: clip_on=False annotation placed outside axes fits on page and is not clipped
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((4.0, 2.5));
    fig.add_bar(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 3.0], 0.8, None)
        .unwrap();
    let base_layout = plotato_layout::solve_layout(&fig).unwrap();

    fig.axes_mut(0).unwrap().add_annotation(AnnotationSpec {
        text: "OUTSIDE_TEXT_MARKER".to_string(),
        x: 1.05,
        y: 0.5,
        color: Some(Color::BLACK),
        font_size: Some(9.0),
        align: TextAlign::Left,
        valign: Default::default(),
        font_weight: Default::default(),
        italic: false,
        linespacing: None,
        in_axes_fraction: true,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: None,
        bbox_edgecolor: None,
        bbox_pad: 0.0,
        bbox_radius_pt: None,
        bbox_linewidth: None,
        clip_on: Some(false),
    });
    let with_ann_layout = plotato_layout::solve_layout(&fig).unwrap();
    let pb = with_ann_layout.axes[0].plot_box;
    assert!(
        pb.width < base_layout.axes[0].plot_box.width - 20.0,
        "right-side clip_on=False annotation must reserve margin inside fixed-width figure"
    );
    let ann_x = pb.x + 1.05 * pb.width;
    let (tw, _) = plotato_style::estimate_text_size("OUTSIDE_TEXT_MARKER", 9.0, false);
    assert!(
        ann_x + tw <= with_ann_layout.figure_width_pt,
        "annotation end ({}) must fit inside figure width ({})",
        ann_x + tw,
        with_ann_layout.figure_width_pt
    );
    let pdf = render_pdf(&fig).unwrap();
    assert_valid_pdf(&pdf);
    let base_pdf = {
        let mut f0 = fig.clone();
        f0.axes_mut(0).unwrap().annotations.clear();
        render_pdf(&f0).unwrap()
    };
    assert_ne!(
        pdf, base_pdf,
        "unclipped outside annotation must contribute visible content to PDF"
    );
}
