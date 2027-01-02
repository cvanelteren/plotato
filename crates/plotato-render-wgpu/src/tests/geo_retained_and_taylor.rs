use super::*;

#[test]
fn geo_orthographic_and_globe3d_borders_rivers_limb_culling_and_diameter() {
    use plotato_core::GeoProjection;
    // 1. Compare Geo Orthographic without vs with borders+rivers (and check 20 deg graticules)
    let make_ortho_fig = |borders: bool, rivers: bool| -> FigureSpec {
        let mut f = FigureSpec::subplots(1, 1);
        f.axes_mut(0).unwrap().projection = AxesProjection::Geo {
            projection: GeoProjection::Orthographic {
                center_lon: -15.0,
                center_lat: 35.0,
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_hex("#DCEBF7").unwrap()),
            land_color: Some(Color::from_hex("#EDEAE2").unwrap()),
            show_borders: borders,
            show_rivers: rivers,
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
        f
    };
    let geo_plain = make_ortho_fig(false, false);
    let geo_full = make_ortho_fig(true, true);
    let geo_plain_cache =
        SceneCache::build(&geo_plain, &solve_layout(&geo_plain).unwrap()).unwrap();
    let geo_full_cache = SceneCache::build(&geo_full, &solve_layout(&geo_full).unwrap()).unwrap();
    assert!(
        geo_full_cache.indices_2d.len() > geo_plain_cache.indices_2d.len(),
        "Geo show_borders + show_rivers should emit additional 2D polyline geometry"
    );
    let geo_img = geo_full_cache.render_rgba(110.0).unwrap();
    assert!(count_non_bg_pixels(&geo_img, [255, 255, 255, 255]) > 2000);

    // 2. Globe3D: default camera (~90% diameter), borders + rivers, and strict limb culling
    let make_globe_fig = |borders: bool, rivers: bool, cull_test_dots: bool| -> FigureSpec {
        let mut f = FigureSpec::subplots(1, 1);
        let ax = f.axes_mut(0).unwrap();
        ax.projection = AxesProjection::Globe3D {
            camera: Camera3D::default(), // distance = 2.6, elev = 28, azim = -55
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::from_hex("#DCEBF7").unwrap(),
            land_color: Color::from_hex("#EDEAE2").unwrap(),
            show_borders: borders,
            show_rivers: rivers,
        };
        if cull_test_dots {
            // Center of view is (lon=-55, lat=28); antipode is (lon=125, lat=-28),
            // and near-limb is ~88 deg away (lon=35, lat=0 -> dot ~ 0.0)
            ax.add_series(SeriesSpec::Scatter {
                x: vec![125.0, 35.0],
                y: vec![-28.0, 0.0],
                sizes: vec![64.0, 64.0],
                color: Color::from_hex("#FF0000").unwrap(),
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
            // Trans-limb line crossing from front hemisphere to back hemisphere
            ax.add_series(SeriesSpec::Line {
                x: vec![-55.0, 35.0, 125.0],
                y: vec![28.0, 0.0, -28.0],
                label: None,
                color: Color::from_hex("#c85a32").unwrap(),
                linewidth: 1.5,
                linestyle: LineStyle::Solid,
                marker: MarkerShape::None,
                markersize: 0.0,
                alpha: 1.0,
                step: StepMode::None,
                zorder: 3,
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
        f
    };

    let g_plain = make_globe_fig(false, false, false);
    let g_full = make_globe_fig(true, true, false);
    let g_culled = make_globe_fig(false, false, true);

    let layout = solve_layout(&g_plain).unwrap();
    let pb = layout.axes[0].plot_box;
    let g_plain_cache = SceneCache::build(&g_plain, &layout).unwrap();
    let g_full_cache = SceneCache::build(&g_full, &layout).unwrap();
    let g_culled_cache = SceneCache::build(&g_culled, &layout).unwrap();

    // Borders + rivers add 3D line geometry
    let plain_lines = match g_plain_cache
        .items
        .iter()
        .find(|it| matches!(it, SceneItem::BatchGlobe(_)))
    {
        Some(SceneItem::BatchGlobe(bg)) => bg.line_range.len(),
        _ => panic!("expected BatchGlobe"),
    };
    let full_lines = match g_full_cache
        .items
        .iter()
        .find(|it| matches!(it, SceneItem::BatchGlobe(_)))
    {
        Some(SceneItem::BatchGlobe(bg)) => bg.line_range.len(),
        _ => panic!("expected BatchGlobe"),
    };
    assert!(
        full_lines > plain_lines,
        "Globe3D show_borders + show_rivers must add 3D line geometry ({full_lines} vs {plain_lines})"
    );

    // Near-limb / back-hemisphere red dots must be completely culled (solid_range == 0)
    let culled_solid = match g_culled_cache
        .items
        .iter()
        .find(|it| matches!(it, SceneItem::BatchGlobe(_)))
    {
        Some(SceneItem::BatchGlobe(bg)) => bg.solid_range.len(),
        _ => panic!("expected BatchGlobe"),
    };
    assert_eq!(
        culled_solid, 0,
        "near/behind-limb Scatter points must be culled so none poke past horizon"
    );

    // Verify projected globe diameter fills ~88-92% of plot_box height
    let img = g_full_cache.render_rgba(120.0).unwrap();
    let cx_px = pt_to_px(pb.center_x(), 120.0).round() as i32;
    let cy_px = pt_to_px(pb.center_y(), 120.0).round() as i32;
    let pb_h_px = pt_to_px(pb.height, 120.0);
    let y0 = pt_to_px(pb.y, 120.0).floor() as i32;
    let y1 = (pt_to_px(pb.bottom(), 120.0).ceil() as i32).min(img.height as i32 - 1);
    let mut min_non_white_y = i32::MAX;
    let mut max_non_white_y = i32::MIN;
    for py in y0..=y1 {
        let idx = ((py as u32 * img.width + cx_px as u32) * 4) as usize;
        if img.pixels[idx] < 248 || img.pixels[idx + 1] < 248 || img.pixels[idx + 2] < 248 {
            min_non_white_y = min_non_white_y.min(py);
            max_non_white_y = max_non_white_y.max(py);
        }
    }
    let diam_px = (max_non_white_y - min_non_white_y) as f64;
    let fill_ratio = diam_px / pb_h_px;
    assert!(
        (0.86..=0.94).contains(&fill_ratio),
        "Globe3D should fill ~88-90% of plot_box height (got fill_ratio={fill_ratio:.3}, diam={diam_px}, pb_h={pb_h_px}, cy={cy_px})"
    );
}

#[test]
fn retained_gpu_scene_2d_pan_zoom_and_3d_orbit() {
    let mut fig = FigureSpec::subplots(1, 2);
    let n = 5000usize;
    let x: Vec<f64> = (0..n).map(|i| i as f64 / n as f64).collect();
    let y: Vec<f64> = x.iter().map(|&v| (v * 20.0).sin()).collect();
    fig.add_line(0, x.clone(), y.clone(), Some("Wave")).unwrap();
    fig.axes[0].add_series(SeriesSpec::Scatter {
        x: x[..200].to_vec(),
        y: y[..200].to_vec(),
        sizes: vec![20.0],
        color: Color::from_hex("#d95f02").unwrap(),
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: MarkerShape::Circle,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 0.9,
        label: None,
        zorder: 2,
        source_len: None,
        source_indices: None,
    });

    fig.axes[1].projection = AxesProjection::ThreeD(Camera3D::default());
    fig.axes[1].add_series(SeriesSpec::Line3D {
        x: vec![0.0, 1.0, 0.5],
        y: vec![0.0, 0.5, 1.0],
        z: vec![0.0, 1.0, 0.2],
        color: Color::from_hex("#2b5b84").unwrap(),
        linewidth: 2.0,
        alpha: 1.0,
        label: None,
        linestyle: plotato_style::LineStyle::Solid,
        dash_pattern: None,
        dash_offset: None,
    });

    let layout = solve_layout(&fig).unwrap();
    let retained = RetainedGpuScene::build(&fig, &layout, &RenderOptions::fast(110.0)).unwrap();

    let base_img = retained
        .render_interactive(&fig, 110.0, false, true)
        .unwrap();
    assert!(base_img.width > 0 && base_img.height > 0);
    assert_eq!(
        base_img.pixels.len(),
        (base_img.width * base_img.height * 4) as usize
    );

    // Pan + zoom 2D axes and orbit 3D camera using only uniform updates (zero rebuild)
    fig.axes[0].config.xlim = Some((0.2, 0.7));
    fig.axes[0].config.ylim = Some((-0.8, 0.8));
    if let AxesProjection::ThreeD(cam) = &mut fig.axes[1].projection {
        cam.azim_deg += 35.0;
        cam.elev_deg += 12.0;
    }
    let moved_img = retained
        .render_interactive(&fig, 110.0, false, true)
        .unwrap();
    assert_eq!(moved_img.width, base_img.width);
    assert_eq!(moved_img.height, base_img.height);
    assert_ne!(
        moved_img.pixels, base_img.pixels,
        "pan/zoom/orbit uniform update must visibly update framebuffer"
    );
}

#[test]
fn extra_titles_and_colorbar_extend_caps_tessellate_and_render() {
    use plotato_core::{ColorbarExtend, GuideSpec, GuideTarget, Side};

    let mut fig = FigureSpec::subplots(1, 2);
    fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 3.0, 2.0], None)
        .unwrap();
    let cfg = &mut fig.axes[0].config;
    cfg.title = Some("Center".to_string());
    cfg.ltitle = Some("Left".to_string());
    cfg.rtitle = Some("Right".to_string());
    cfg.ultitle = Some("UL".to_string());
    cfg.uctitle = Some("UC".to_string());
    cfg.urtitle = Some("UR".to_string());
    cfg.lltitle = Some("LL".to_string());
    cfg.lctitle = Some("LC".to_string());
    cfg.lrtitle = Some("LR".to_string());

    fig.add_line(1, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Axes(0),
        side: Side::Right,
        colormap: "Viridis".to_string(),
        vmin: 0.0,
        vmax: 10.0,
        label: Some("Vert".to_string()),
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
        target: GuideTarget::Axes(1),
        side: Side::Bottom,
        colormap: "Fire".to_string(),
        vmin: -1.0,
        vmax: 1.0,
        label: Some("Horiz".to_string()),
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

    let layout = solve_layout(&fig).unwrap();
    let scene = SceneCache::build(&fig, &layout).unwrap();
    for expected in [
        "Center", "Left", "Right", "UL", "UC", "UR", "LL", "LC", "LR",
    ] {
        assert!(
            scene.labels.iter().any(|l| l.text == expected),
            "missing extra title {expected}"
        );
    }
    let img = render_rgba(&fig, 96.0).unwrap();
    assert!(img.width > 0 && img.height > 0);
}

#[test]
fn taylor_diagram_quadrants_rmsd_and_clipping_render() {
    for &quadrant in &[1_u8, 2_u8] {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = AxesProjection::Taylor {
            quadrant,
            std_max: Some(1.5),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: Vec::new(),
            theta_unit: None,
            corr_label: None,
        };
        // Include points both inside and outside smax=1.5 to verify arc clipping
        fig.axes[0].add_series(SeriesSpec::Line {
            x: vec![0.4, 0.8, 1.8],
            y: vec![0.5, 0.6, 1.2],
            label: Some("Model A".to_string()),
            color: Color::from_hex("#2b5b84").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::Circle,
            markersize: 5.0,
            alpha: 1.0,
            step: plotato_core::StepMode::None,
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
        fig.axes[0].add_series(SeriesSpec::ErrorBar {
            x: vec![0.7, 2.0],
            y: vec![0.4, 0.4],
            xerr: Some(vec![0.1, 0.1]),
            yerr: Some(vec![0.1, 0.1]),
            color: Color::from_hex("#c85a32").unwrap(),
            linewidth: 1.0,
            capsize: 3.0,
            xerr_low: None,
            yerr_low: None,
            ecolor: None,
            elinewidth: None,
            capthick: None,
            marker: MarkerShape::Square,
            markersize: 4.0,
            alpha: 1.0,
            label: Some("Obs".to_string()),
            zorder: 3,
        });

        let layout = solve_layout(&fig).unwrap();
        let scene = SceneCache::build(&fig, &layout).unwrap();
        assert!(scene.labels.iter().any(|l| l.text == "0.99"));
        if quadrant == 2 {
            assert!(scene.labels.iter().any(|l| l.text == "-0.6"));
        }
        let img = render_rgba(&fig, 96.0).unwrap();
        assert!(img.width > 0 && img.height > 0);
    }
}
