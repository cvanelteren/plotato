use super::*;

#[test]
fn wave2_custom_cmap_theme_override_discrete_cb_per_axis_legend_ann_and_geo_gridded() {
    use plotato_core::{
        AbcLocation, AnnotationSpec, AxesProjection, ColorNorm, ColorbarExtend, GeoProjection,
        GuideSpec, GuideTarget, LegendEntry, LegendLocation, LegendSwatchKind, ScaleKind,
        SeriesSpec, Side, ThemeOverride,
    };
    use plotato_style::{Color, HatchPattern, MarkerShape, TextAlign, TickDirection};

    // 1. Custom colormap, ThemeOverride, per-axis formatting, Discrete colorbar, Legend, Annotation
    let mut fig = FigureSpec::subplots(2, 2);
    fig.custom_colormaps.insert(
        "CustomRamp".to_string(),
        vec![
            [10, 20, 80, 255],
            [60, 140, 190, 255],
            [240, 210, 80, 255],
            [200, 40, 30, 255],
        ],
    );
    fig.theme_override = Some(ThemeOverride {
        font_size: Some(9.5),
        axes_facecolor: Some(Color::from_hex("#f7f9fc").unwrap()),
        figure_facecolor: Some(Color::from_hex("#ffffff").unwrap()),
        axes_grid: Some(true),
        axes_grid_minor: Some(true),
        grid_minor_alpha: Some(0.25),
        ..ThemeOverride::default()
    });

    // Subplot 0: New ScaleKinds (Symlog, Power inverse, Exp, Cutoff, Asinh) + per-axis formatting + Annotations
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.add_series(SeriesSpec::Line {
            x: vec![-10.0, -1.0, 0.0, 1.0, 10.0],
            y: vec![-5.0, -0.5, 0.0, 0.5, 5.0],
            label: Some("Signal".into()),
            color: Color::from_hex("#1d4ed8").unwrap(),
            linewidth: 1.5,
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
        ax.config.xscale = ScaleKind::Asinh { linear_width: 1.0 };
        ax.config.yscale = ScaleKind::Symlog {
            linthresh: 1.0,
            linscale: 1.0,
            base: 10.0,
        };
        ax.config.grid_minor_x = Some(true);
        ax.config.grid_minor_y = Some(true);
        ax.config.tick_rotation_y = 30.0;
        ax.config.tick_label_size_x = Some(7.5);
        ax.config.tick_label_size_y = Some(8.5);
        ax.config.tick_dir_x = Some(TickDirection::InOut);
        ax.config.tick_dir_y = Some(TickDirection::In);
        ax.config.x_tick_loc = Some(Side::Top);
        ax.config.y_tick_loc = Some(Side::Right);
        ax.config.x_bounds = Some((-8.0, 8.0));
        ax.config.y_bounds = Some((-4.0, 4.0));
        ax.config.x_spine_loc = Some("zero".to_string());
        ax.config.y_spine_loc = Some("center".to_string());
        ax.config.abc_override = Some("i".to_string());
        ax.config.abc_loc_override = Some(AbcLocation::UpperLeftInner);
        ax.add_annotation(AnnotationSpec {
            text: "Rotated Halo".to_string(),
            x: 0.5,
            y: 0.5,
            color: Some(Color::from_hex("#111827").unwrap()),
            font_size: Some(9.0),
            align: TextAlign::Center,
            valign: Default::default(),
            font_weight: Default::default(),
            linespacing: None,
            in_axes_fraction: true,
            rotation_deg: 25.0,
            border_color: Some(Color::WHITE),
            border_width: 1.5,
            bbox_facecolor: Some(Color::from_hex("#fef3c7").unwrap()),
            bbox_edgecolor: Some(Color::from_hex("#d97706").unwrap()),
            bbox_pad: 3.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
            italic: false,
            clip_on: None,
            font_family: None,
        });
    }

    // Subplot 1: QuadMesh with custom reversed colormap + Discrete colorbar (reverse + draw_edges + tick_loc) + Legend upgrades
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.config.xscale = ScaleKind::Power {
            gamma: 2.0,
            inverse: true,
        };
        ax.config.yscale = ScaleKind::Cutoff {
            thresholds: vec![1.0, 3.0],
            scales: vec![1.0, 0.2, 1.0],
        };
        ax.config.color_norm = ColorNorm::Discrete {
            boundaries: vec![0.0, 2.5, 5.0, 7.5, 10.0],
            inner: Box::new(ColorNorm::Linear),
            inner_vmin: None,
            inner_vmax: None,
            descending: false,
        };
        ax.add_series(SeriesSpec::QuadMesh {
            x_edges: vec![0.0, 1.0, 2.0, 3.0, 4.0],
            y_edges: vec![0.0, 1.5, 3.0, 4.5],
            z: vec![1.0, 3.0, 6.0, 9.0, 2.0, 4.0, 7.0, 8.0, 1.5, 5.5, 6.5, 9.5],
            nrows: 3,
            ncols: 4,
            colormap: "CustomRamp_r".to_string(),
            vmin: Some(0.0),
            vmax: Some(10.0),
            alpha: 1.0,
            edgecolor: None,
            linewidth: None,
            label: Some("Mesh".into()),
            zorder: 0,
        });
        fig.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Axes(1),
            side: Side::Right,
            colormap: "CustomRamp".to_string(),
            vmin: 0.0,
            vmax: 10.0,
            label: Some("Discrete".into()),
            ticks: None,
            width_pt: None,
            pad_pt: None,
            extend: ColorbarExtend::Both,
            inset: None,
            norm: Some(ColorNorm::Discrete {
                boundaries: vec![0.0, 2.5, 5.0, 7.5, 10.0],
                inner: Box::new(ColorNorm::Power { gamma: 0.8 }),
                inner_vmin: None,
                inner_vmax: None,
                descending: false,
            }),
            length_frac: Some(0.8),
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
        fig.guides.push(GuideSpec::Legend {
            target: GuideTarget::Axes(1),
            loc: LegendLocation::UpperLeft,
            entries: vec![
                LegendEntry {
                    label: "Hatched".into(),
                    color: Color::from_hex("#3b82f6").unwrap(),
                    kind: LegendSwatchKind::Patch,
                    markersize: None,
                    edgecolor: Some(Color::from_hex("#1e3a8a").unwrap()),
                    hatch: Some(HatchPattern::Slash),
                    markerfacecolor: None,
                    markeredgewidth: None,
                    text_color: None,
                    entry_id: None,
                    source: None,
                },
                LegendEntry {
                    label: "BigPt".into(),
                    color: Color::from_hex("#ef4444").unwrap(),
                    kind: LegendSwatchKind::Marker {
                        marker: MarkerShape::Star,
                    },
                    markersize: Some(7.0),
                    edgecolor: Some(Color::BLACK),
                    hatch: None,
                    markerfacecolor: None,
                    markeredgewidth: None,
                    text_color: None,
                    entry_id: None,
                    source: None,
                },
            ],
            title: Some("Items".into()),
            ncols: Some(1),
            frameon: Some(true),
            fontsize: Some(7.5),
            order: None,
            center: false,
            alphabetize: false,
            reverse: false,
            facecolor: Some(Color::from_hex("#f3f4f6").unwrap()),
            edgecolor: Some(Color::from_hex("#111827").unwrap()),
            frame_alpha: Some(0.85),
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
    }

    // Subplot 2: Geo QuadMesh + Contourf + Contour on Robinson (with antimeridian & NaNs)
    {
        let ax = fig.axes_mut(2).unwrap();
        ax.projection = AxesProjection::Geo {
            projection: GeoProjection::Robinson,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: None,
            land_color: None,
            show_borders: true,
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
        let x_edges: Vec<f64> = (-180..=180).step_by(30).map(|v| v as f64).collect();
        let y_edges: Vec<f64> = (-90..=90).step_by(30).map(|v| v as f64).collect();
        let ncols = x_edges.len() - 1;
        let nrows = y_edges.len() - 1;
        let mut z = Vec::with_capacity(nrows * ncols);
        for r in 0..nrows {
            for c in 0..ncols {
                if r == 0 && c == 0 {
                    z.push(f64::NAN);
                } else {
                    z.push((r as f64) * 1.5 + (c as f64) * 0.5);
                }
            }
        }
        ax.add_series(SeriesSpec::QuadMesh {
            x_edges,
            y_edges,
            z,
            nrows,
            ncols,
            colormap: "CustomRamp".to_string(),
            vmin: Some(0.0),
            vmax: Some(14.0),
            alpha: 0.85,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: 0,
        });
        let cx: Vec<f64> = (-180..=180).step_by(30).map(|v| v as f64).collect();
        let cy: Vec<f64> = (-80..=80).step_by(20).map(|v| v as f64).collect();
        let cz: Vec<f64> = cy
            .iter()
            .flat_map(|&lat| {
                cx.iter()
                    .map(move |&lon| (lon / 90.0).cos() * (lat / 45.0).cos())
            })
            .collect();
        ax.add_series(SeriesSpec::Contour {
            x: cx,
            y: cy,
            z: cz,
            nrows: 9,
            ncols: 13,
            levels: vec![-0.8, -0.4, 0.0, 0.4, 0.8],
            filled: false,
            extend: plotato_core::ColorbarExtend::Neither,
            colormap: "Viridis".to_string(),
            vmin: Some(-1.0),
            vmax: Some(1.0),
            linewidth: 0.9,
            linewidths: None,
            linestyles: None,
            alpha: 0.9,
            label: None,
            zorder: 2,
        });
    }

    // Subplot 3: Geo Image + filled Contour on Orthographic
    {
        let ax = fig.axes_mut(3).unwrap();
        ax.projection = AxesProjection::Geo {
            projection: GeoProjection::Orthographic {
                center_lon: 0.0,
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
        let nrows = 8;
        let ncols = 16;
        let img_data: Vec<f64> = (0..nrows * ncols)
            .map(|i| (i as f64) / ((nrows * ncols) as f64))
            .collect();
        ax.add_series(SeriesSpec::Image {
            data: img_data,
            nrows,
            ncols,
            extent: Some([-180.0, 180.0, -85.0, 85.0]),
            colormap: "CustomRamp".to_string(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: 0.65,
            label: None,
            zorder: 0,
        });
        let cx: Vec<f64> = (-120..=120).step_by(30).map(|v| v as f64).collect();
        let cy: Vec<f64> = (-60..=60).step_by(20).map(|v| v as f64).collect();
        let cz: Vec<f64> = cy
            .iter()
            .flat_map(|&lat| {
                cx.iter()
                    .map(move |&lon| (lon / 60.0).sin() + (lat / 45.0).cos())
            })
            .collect();
        ax.add_series(SeriesSpec::Contour {
            x: cx,
            y: cy,
            z: cz,
            nrows: 7,
            ncols: 9,
            levels: vec![-1.0, 0.0, 1.0, 2.0],
            filled: true,
            extend: plotato_core::ColorbarExtend::Neither,
            colormap: "Fire".to_string(),
            vmin: Some(-1.5),
            vmax: Some(2.0),
            linewidth: 0.8,
            linewidths: None,
            linestyles: None,
            alpha: 0.7,
            label: None,
            zorder: 1,
        });
    }

    let layout = solve_layout(&fig).unwrap();
    let scene = SceneCache::build(&fig, &layout).unwrap();
    assert_eq!(scene.clear_color, Color::from_hex("#ffffff").unwrap());
    assert!(
        scene.labels.iter().any(|l| {
            l.text == "Rotated Halo"
                && (l.rotation_deg - 25.0).abs() < 1e-6
                && l.border_color == Some(Color::WHITE)
                && (l.border_width_pt - 1.5).abs() < 1e-6
        }),
        "annotation rotation & halo must propagate into TextLabel"
    );
    assert!(
        scene
            .labels
            .iter()
            .any(|l| (l.rotation_deg - (-30.0)).abs() < 1e-6 && (l.font_size_pt - 8.5).abs() < 1e-6),
        "tick_rotation_y and tick_label_size_y must propagate into TextLabel"
    );

    let img = render_rgba_with_layout(&fig, &layout, 96.0).unwrap();
    assert!(img.width > 0 && img.height > 0);
    assert!(count_non_bg_pixels(&img, [255, 255, 255, 255]) > 1500);

    let retained = RetainedGpuScene::build(&fig, &layout, &RenderOptions::fast(96.0)).unwrap();
    fig.axes[0].config.xlim = Some((-5.0, 5.0));
    fig.axes[0].config.ylim = Some((-2.0, 2.0));
    let panned = retained
        .render_interactive(&fig, 96.0, false, true)
        .unwrap();
    assert!(panned.width > 0 && panned.height > 0);
}

#[test]
fn regional_geo_polar_config_taylor_units_and_interactive_locator_wgpu() {
    use plotato_core::{
        AxesProjection, FormatterSpec, GeoProjection, LocatorSpec, PolarConfig, SeriesSpec,
    };

    // 1. Regional Geo (Europe) with lonlim/latlim, boundary labels, lakes, and custom colors
    let mut geo_fig = FigureSpec::subplots(1, 1);
    geo_fig.axes[0].projection = AxesProjection::Geo {
        projection: GeoProjection::PlateCarree,
        show_coastlines: true,
        show_graticules: true,
        ocean_color: Some(Color::from_hex("#cfe7f5").unwrap()),
        land_color: Some(Color::from_hex("#ebe5d8").unwrap()),
        show_borders: true,
        show_rivers: true,
        center_lon: 0.0,
        lonlim: Some((-15.0, 45.0)),
        latlim: Some((35.0, 70.0)),
        boundinglat: None,
        lon_step: Some(15.0),
        lat_step: Some(10.0),
        show_labels: true,
        show_lon_labels: Some(true),
        show_lat_labels: Some(true),
        dms: false,
        show_lakes: true,
        round_boundary: true,
        show_minor_graticules: Some(true),
        coast_color: Some(Color::from_hex("#334155").unwrap()),
        border_color: Some(Color::from_hex("#94a3b8").unwrap()),
        river_color: Some(Color::from_hex("#2563eb").unwrap()),
        lake_color: Some(Color::from_hex("#93c5fd").unwrap()),
        show_innerborders: false,
        innerborders_color: None,
        lon_label_sides: None,
        lat_label_sides: None,
        rotate_labels: false,
        lon_lines: None,
        lat_lines: None,
    };
    let geo_layout = solve_layout(&geo_fig).unwrap();
    let geo_scene = SceneCache::build(&geo_fig, &geo_layout).unwrap();
    assert!(
        geo_scene.labels.iter().any(|l| l.text == "15°E")
            && geo_scene.labels.iter().any(|l| l.text == "50°N"),
        "Geo regional labels must be emitted: {:?}",
        geo_scene.labels.iter().map(|l| &l.text).collect::<Vec<_>>()
    );
    let geo_img = render_rgba_with_layout(&geo_fig, &geo_layout, 96.0).unwrap();
    assert!(count_non_bg_pixels(&geo_img, [255, 255, 255, 255]) > 1500);

    // 2. Polar with theta0_deg=90, theta_dir=-1, thetalim, r0, r_label_pos_deg, labels
    let mut polar_fig = FigureSpec::subplots(1, 1);
    polar_fig.axes[0].projection = AxesProjection::Polar;
    polar_fig.axes[0].config.polar = PolarConfig {
        theta0_deg: 90.0,
        theta_dir: -1.0,
        thetalim: Some((0.0, 180.0)),
        r0: Some(1.0),
        r_label_pos_deg: 45.0,
        show_r_border: true,
        r_scale_log: false,
        theta_step_deg: Some(45.0),
        theta_label: Some("Azimuth".into()),
        r_label: Some("Radius".into()),
    };
    polar_fig.axes[0].config.ylim = Some((0.0, 5.0));
    polar_fig.axes[0].add_series(SeriesSpec::Line {
        x: vec![
            0.0,
            std::f64::consts::FRAC_PI_4,
            std::f64::consts::FRAC_PI_2,
            3.0 * std::f64::consts::FRAC_PI_4,
            std::f64::consts::PI,
        ],
        y: vec![1.5, 2.5, 3.5, 4.0, 2.0],
        label: None,
        color: Color::from_hex("#dc2626").unwrap(),
        linewidth: 1.8,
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
    let polar_layout = solve_layout(&polar_fig).unwrap();
    let polar_scene = SceneCache::build(&polar_fig, &polar_layout).unwrap();
    assert!(polar_scene.labels.iter().any(|l| l.text == "Azimuth"));
    assert!(polar_scene.labels.iter().any(|l| l.text == "Radius"));
    assert!(polar_scene.labels.iter().any(|l| l.text == "90°"));
    assert!(!polar_scene.labels.iter().any(|l| l.text == "270°"));
    let polar_img = render_rgba_with_layout(&polar_fig, &polar_layout, 96.0).unwrap();
    assert!(polar_img.width > 0 && polar_img.height > 0);

    // 3. Taylor Q1..=Q4 with corr_label, custom corr_ticks, and theta_unit="deg"
    for &q in &[1_u8, 2_u8, 3_u8, 4_u8] {
        let mut t_fig = FigureSpec::subplots(1, 1);
        t_fig.axes[0].projection = AxesProjection::Taylor {
            quadrant: q,
            std_max: Some(2.0),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: vec![0.0, 0.5, 0.8660254],
            theta_unit: Some("deg".into()),
            corr_label: Some("Angle / Corr".into()),
        };
        t_fig.axes[0].add_series(SeriesSpec::Scatter {
            x: vec![0.8, -0.5],
            y: vec![0.9, 0.7],
            sizes: vec![24.0],
            color: Color::from_hex("#2563eb").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 2,
            source_len: None,
            source_indices: None,
        });
        let t_layout = solve_layout(&t_fig).unwrap();
        let t_scene = SceneCache::build(&t_fig, &t_layout).unwrap();
        assert!(t_scene.labels.iter().any(|l| l.text == "Angle / Corr"));
        assert!(t_scene.labels.iter().any(|l| l.text == "90°"));
        assert!(t_scene.labels.iter().any(|l| l.text == "60°"));
        assert!(t_scene.labels.iter().any(|l| l.text == "30°"));
        let t_img = render_rgba_with_layout(&t_fig, &t_layout, 96.0).unwrap();
        assert!(t_img.width > 0 && t_img.height > 0);
    }

    // 4. Interactive pan/zoom preserves live LocatorSpec & FormatterSpec
    let mut live_fig = FigureSpec::subplots(1, 1);
    live_fig
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    live_fig.axes[0].config.xlim = Some((0.0, 1.0));
    live_fig.axes[0].config.ylim = Some((0.0, 1.0));
    live_fig.axes[0].config.x_locator = Some(LocatorSpec::Multiple {
        base: 0.25,
        offset: 0.0,
    });
    live_fig.axes[0].config.x_formatter = Some(FormatterSpec::Percent {
        xmax: 1.0,
        decimals: Some(0),
        symbol: "%".into(),
    });
    let live_layout = solve_layout(&live_fig).unwrap();
    let retained =
        RetainedGpuScene::build(&live_fig, &live_layout, &RenderOptions::fast(96.0)).unwrap();
    live_fig.axes[0].config.xlim = Some((0.0, 0.5));
    let panned = retained
        .render_interactive(&live_fig, 96.0, false, true)
        .unwrap();
    assert!(panned.width > 0 && panned.height > 0);
}
