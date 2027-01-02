use super::*;

#[test]
fn render_rgba_and_png_single_plot_dimensions_and_header() {
    let mut fig = FigureSpec::subplots(1, 1).with_suptitle("GPU Single Plot");
    fig.add_line(
        0,
        vec![0.0, 1.0, 2.0, 3.0, 4.0],
        vec![0.2, 1.4, 0.8, 2.2, 1.9],
        Some("Signal"),
    )
    .unwrap();
    fig.add_scatter(0, vec![1.0, 2.0, 3.0], vec![1.4, 0.8, 2.2], Some("Samples"))
        .unwrap();
    let ax = fig.axes_mut(0).unwrap();
    ax.set_title("Title")
        .set_xlabel("Time (s)")
        .set_ylabel("Amplitude");
    ax.config.grid_x = Some(true);
    ax.config.grid_y = Some(true);
    fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperLeft, None, None);

    let dpi = 120.0;
    let layout = solve_layout(&fig).unwrap();
    let expected_w = pt_to_px(layout.figure_width_pt, dpi).round().max(1.0) as u32;
    let expected_h = pt_to_px(layout.figure_height_pt, dpi).round().max(1.0) as u32;

    let img = render_rgba(&fig, dpi).unwrap();
    assert_eq!(img.width, expected_w);
    assert_eq!(img.height, expected_h);
    assert_eq!(img.pixels.len(), (expected_w * expected_h * 4) as usize);

    let non_white = count_non_bg_pixels(&img, [255, 255, 255, 255]);
    assert!(
        non_white > 400,
        "rendered image looks blank (non_white={non_white})"
    );

    let png_bytes = render_png(&fig, dpi).unwrap();
    assert!(png_bytes.len() > 100);
    assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n");
}

#[test]
fn multi_subplot_all_12_2d_series_and_guides() {
    let mut fig = FigureSpec::subplots(2, 3)
        .with_suptitle("All 2D Series GPU Suite")
        .with_abc(AbcConfig {
            style: "(a)".to_string(),
            loc: AbcLocation::UpperLeftOuter,
        });

    // Subplot 0: Line (NaN split, dashed, step, markers) + FillBetween + ErrorBar
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.set_title("Lines & Error");
        ax.set_xlabel("X").set_ylabel("Y");
        ax.config.tick_rotation_x = -30.0;
        ax.config.minor_ticks_x = Some(true);
        ax.config.minor_ticks_y = Some(true);
        ax.add_series(SeriesSpec::FillBetween {
            x: vec![0.0, 1.0, 2.0, 3.0],
            y1: vec![0.5, 1.0, 0.7, 1.5],
            y2: vec![1.2, 2.0, 1.6, 2.4],
            color: Color::from_hex("#2b5b84").unwrap(),
            alpha: 0.25,
            edgecolor: Some(Color::from_hex("#2b5b84").unwrap()),
            edgewidth: 0.6,
            label: Some("Band".into()),
            hatch: HatchPattern::None,
            zorder: 0,
        });
        ax.add_series(SeriesSpec::Line {
            x: vec![0.0, 1.0, f64::NAN, 2.0, 3.0],
            y: vec![1.0, 1.8, f64::NAN, 1.2, 2.1],
            label: Some("Dashed".into()),
            color: Color::from_hex("#c85a32").unwrap(),
            linewidth: 1.6,
            linestyle: LineStyle::Dashed,
            marker: MarkerShape::TriangleUp,
            markersize: 5.0,
            alpha: 1.0,
            step: StepMode::Mid,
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
        ax.add_series(SeriesSpec::ErrorBar {
            x: vec![0.5, 1.5, 2.5],
            y: vec![1.1, 1.6, 1.9],
            xerr: Some(vec![0.1, 0.15, 0.1]),
            yerr: Some(vec![0.2, 0.25, 0.18]),
            color: Color::from_hex("#2a7b76").unwrap(),
            linewidth: 1.1,
            capsize: 3.0,
            xerr_low: None,
            yerr_low: None,
            ecolor: None,
            elinewidth: None,
            capthick: None,
            marker: MarkerShape::Diamond,
            markersize: 4.5,
            alpha: 1.0,
            label: Some("Err".into()),
            zorder: 2,
        });
        ax.add_annotation(AnnotationSpec {
            text: "Peak".into(),
            x: 0.75,
            y: 0.85,
            color: None,
            font_size: Some(8.0),
            align: TextAlign::Center,
            valign: Default::default(),
            font_weight: Default::default(),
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
            italic: false,
            clip_on: None,
            font_family: None,
        });
    }

    // Subplot 1: Scatter (colormap + multiple marker shapes)
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.set_title("Scatter");
        ax.add_series(SeriesSpec::Scatter {
            x: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            y: vec![1.2, 2.5, 1.8, 3.1, 2.2],
            sizes: vec![16.0, 25.0, 36.0, 49.0, 25.0],
            color: Color::from_hex("#2b5b84").unwrap(),
            c_values: Some(vec![0.0, 0.25, 0.5, 0.75, 1.0]),
            colormap: Some("Viridis".into()),
            vmin: Some(0.0),
            vmax: Some(1.0),
            marker: MarkerShape::Star,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.9,
            label: Some("Stars".into()),
            zorder: 1,
            source_len: None,
            source_indices: None,
        });
    }

    // Subplot 2: Bar + Histogram
    {
        let ax = fig.axes_mut(2).unwrap();
        ax.set_title("Bar & Hist");
        ax.add_bar(
            vec![0.5, 1.5, 2.5],
            vec![2.0, 3.5, 1.5],
            0.5,
            Some("Bars"),
            &Theme::ultraplot(),
        );
        ax.add_histogram(
            vec![0.2, 0.4, 0.7, 1.1, 1.2, 1.3, 1.8, 2.2, 2.7],
            5,
            Some("Hist"),
            &Theme::ultraplot(),
        );
    }

    // Subplot 3: BoxPlot + ViolinPlot
    {
        let ax = fig.axes_mut(3).unwrap();
        ax.set_title("Box & Violin");
        ax.set_xlabel("X").set_ylabel("Value");
        ax.add_series(SeriesSpec::BoxPlot {
            groups: vec![BoxGroupData {
                label: Some("G1".into()),
                values: vec![1.0, 1.5, 2.0, 2.2, 2.5, 3.0, 4.8],
            }],
            positions: vec![1.0],
            width: 0.4,
            horizontal: false,
            show_fliers: true,
            show_means: true,
            color: Color::from_hex("#2b5b84").unwrap(),
            edgecolor: Color::from_hex("#22252A").unwrap(),
            alpha: 0.75,
            label: Some("Box".into()),
            hatch: HatchPattern::None,
            zorder: 1,
        });
        ax.add_series(SeriesSpec::ViolinPlot {
            groups: vec![ViolinGroupData {
                label: Some("G2".into()),
                values: vec![1.2, 1.4, 1.8, 2.0, 2.1, 2.4, 2.8, 3.1],
            }],
            positions: vec![2.0],
            width: 0.5,
            horizontal: false,
            side: plotato_core::ViolinSide::Both,
            show_box: true,
            show_median: true,
            color: Color::from_hex("#d4a03c").unwrap(),
            edgecolor: Color::from_hex("#22252A").unwrap(),
            alpha: 0.75,
            label: Some("Violin".into()),
            zorder: 1,
        });
    }

    // Subplot 4: Image + Contour (lines) + Quiver
    {
        let ax = fig.axes_mut(4).unwrap();
        ax.set_title("Image & Quiver");
        ax.add_series(SeriesSpec::Image {
            data: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            nrows: 3,
            ncols: 3,
            extent: Some([0.0, 3.0, 0.0, 3.0]),
            colormap: "Fire".into(),
            vmin: Some(0.0),
            vmax: Some(8.0),
            origin_lower: true,
            interpolation: Interpolation::Bilinear,
            alpha: 0.9,
            label: None,
            zorder: 0,
        });
        ax.add_series(SeriesSpec::Contour {
            x: vec![0.5, 1.5, 2.5],
            y: vec![0.5, 1.5, 2.5],
            z: vec![0.0, 1.0, 2.0, 1.0, 2.5, 3.0, 2.0, 3.0, 4.0],
            nrows: 3,
            ncols: 3,
            levels: vec![1.0, 2.0, 3.0],
            filled: false,
            extend: plotato_core::ColorbarExtend::Neither,
            colormap: "Ice".into(),
            vmin: Some(0.0),
            vmax: Some(4.0),
            linewidth: 1.0,
            linewidths: None,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        ax.add_series(SeriesSpec::Quiver {
            x: vec![0.8, 2.2],
            y: vec![0.8, 2.2],
            u: vec![0.5, -0.4],
            v: vec![0.4, 0.6],
            color: Color::WHITE,
            scale: None,
            linewidth: 1.2,
            head_length: 4.0,
            head_width: 3.0,
            alpha: 1.0,
            label: None,
            zorder: 2,
        });
    }

    // Subplot 5: QuadMesh + Filled Contour
    {
        let ax = fig.axes_mut(5).unwrap();
        ax.set_title("QuadMesh & Contourf");
        ax.add_series(SeriesSpec::QuadMesh {
            x_edges: vec![0.0, 1.0, 2.0, 3.0],
            y_edges: vec![0.0, 1.0, 2.0],
            z: vec![0.1, 0.4, 0.9, 0.3, 0.7, 1.0],
            nrows: 2,
            ncols: 3,
            colormap: "Glacial".into(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            alpha: 0.7,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: 0,
        });
        ax.add_series(SeriesSpec::Contour {
            x: vec![0.0, 1.5, 3.0],
            y: vec![0.0, 1.0, 2.0],
            z: vec![0.0, 0.5, 1.0, 0.4, 0.9, 0.3, 0.8, 0.2, 0.6],
            nrows: 3,
            ncols: 3,
            levels: vec![0.2, 0.5, 0.8],
            filled: true,
            extend: plotato_core::ColorbarExtend::Neither,
            colormap: "Plasma".into(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            linewidth: 1.0,
            linewidths: None,
            linestyles: None,
            alpha: 0.5,
            label: None,
            zorder: 1,
        });
    }

    fig.add_colorbar(
        GuideTarget::Axes(4),
        Side::Right,
        "Fire",
        0.0,
        8.0,
        Some("Heat"),
    );
    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::UpperLeft,
        None,
        Some("Series"),
    );

    let img = render_rgba(&fig, 120.0).unwrap();
    assert!(count_non_bg_pixels(&img, [255, 255, 255, 255]) > 5000);
    let png = encode_png(&img).unwrap();
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
}

#[test]
fn hardware_z_buffer_3d_intersecting_surfaces_and_latency() {
    // Two intersecting 3D surfaces:
    // Plane A (horizontal at z = 0.0, red via Mesh3D) and Plane B (tilted z = x, blue via Mesh3D),
    // added in reverse order so painter's algo without Z-buffer would fail on half the surface!
    let mut fig = FigureSpec::subplots(1, 1).with_suptitle("3D Hardware Z-Buffer");
    let ax = fig.axes_mut(0).unwrap();
    ax.projection = AxesProjection::ThreeD(Camera3D {
        elev_deg: 24.0,
        azim_deg: -50.0,
        distance: 2.3,
        fov_deg: 38.0,
        orthographic: false,
    });
    ax.config.xlim = Some((-1.0, 1.0));
    ax.config.ylim = Some((-1.0, 1.0));
    ax.config.zlim = Some((-1.0, 1.0));
    ax.set_xlabel("X").set_ylabel("Y").set_ylabel("Y");
    ax.config.zlabel = Some("Z Axis".into());

    // Intersecting mesh 1 (bright red horizontal plane z = 0.0)
    ax.add_series(SeriesSpec::Mesh3D {
        vertices: vec![
            [-0.9, -0.9, 0.0],
            [0.9, -0.9, 0.0],
            [0.9, 0.9, 0.0],
            [-0.9, 0.9, 0.0],
        ],
        indices: vec![[0, 1, 2], [0, 2, 3]],
        vertex_colors: None,
        face_color: Color::from_rgba8(220, 40, 40, 255),
        alpha: 1.0,
        label: Some("Red Plane".into()),
    });

    // Intersecting mesh 2 (deep blue tilted plane z = x)
    ax.add_series(SeriesSpec::Mesh3D {
        vertices: vec![
            [-0.9, -0.9, -0.9],
            [0.9, -0.9, 0.9],
            [0.9, 0.9, 0.9],
            [-0.9, 0.9, -0.9],
        ],
        indices: vec![[0, 1, 2], [0, 2, 3]],
        vertex_colors: None,
        face_color: Color::from_rgba8(35, 95, 220, 255),
        alpha: 1.0,
        label: Some("Blue Plane".into()),
    });

    // Also include Surface3D, Scatter3D, Line3D in a second test figure for full coverage
    let layout = solve_layout(&fig).unwrap();
    let pb = layout.axes[0].plot_box;

    // Warm up GPU context once, then measure cached GPU render latency
    let cache = SceneCache::build(&fig, &layout).unwrap();
    let _warmup = cache.render_rgba(120.0).unwrap();

    let t0 = Instant::now();
    let img = cache.render_rgba(120.0).unwrap();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!("[plotato-render-wgpu] cached 3D frame render latency: {elapsed_ms:.2} ms");

    // Inspect pixels inside plot_box: BOTH red-dominant and blue-dominant pixels must be visible
    // because the two planes intersect along x = 0!
    let x0 = pt_to_px(pb.x, 120.0).floor() as u32;
    let y0 = pt_to_px(pb.y, 120.0).floor() as u32;
    let x1 = (pt_to_px(pb.right(), 120.0).ceil() as u32).min(img.width);
    let y1 = (pt_to_px(pb.bottom(), 120.0).ceil() as u32).min(img.height);

    let mut red_pixels = 0usize;
    let mut blue_pixels = 0usize;
    for py in y0..y1 {
        for px in x0..x1 {
            let idx = ((py * img.width + px) * 4) as usize;
            let r = img.pixels[idx] as i16;
            let g = img.pixels[idx + 1] as i16;
            let b = img.pixels[idx + 2] as i16;
            if r > b + 40 && r > g + 40 {
                red_pixels += 1;
            } else if b > r + 40 && b > g + 40 {
                blue_pixels += 1;
            }
        }
    }
    assert!(
        red_pixels > 100 && blue_pixels > 100,
        "expected intersecting red & blue planes via hardware Z-buffer, got red={red_pixels}, blue={blue_pixels}"
    );
}

#[test]
fn surface3d_scatter3d_line3d_render_cleanly() {
    let mut fig = FigureSpec::subplots(1, 1);
    let ax = fig.axes_mut(0).unwrap();
    ax.projection = AxesProjection::ThreeD(Camera3D::default());
    ax.set_title("3D Surface + Scatter + Line");
    ax.config.zlabel = Some("Elevation".into());

    let n = 12usize;
    let xs: Vec<f64> = (0..n)
        .map(|i| -1.0 + 2.0 * (i as f64 / (n - 1) as f64))
        .collect();
    let ys = xs.clone();
    let mut zs = Vec::with_capacity(n * n);
    for &y in &ys {
        for &x in &xs {
            zs.push((x * x + y * y).cos() * 0.5);
        }
    }
    ax.add_series(SeriesSpec::Surface3D {
        x: xs,
        y: ys,
        z: zs,
        nrows: n,
        ncols: n,
        colormap: "Fire".into(),
        vmin: None,
        vmax: None,
        wireframe: true,
        alpha: 1.0,
        label: None,
        vertex_colors: None,
    });
    ax.add_series(SeriesSpec::Scatter3D {
        x: vec![-0.4, 0.0, 0.4],
        y: vec![-0.4, 0.0, 0.4],
        z: vec![0.4, 0.6, 0.4],
        sizes: vec![36.0],
        color: Color::from_hex("#2a7b76").unwrap(),
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        alpha: 1.0,
        label: None,
    });
    ax.add_series(SeriesSpec::Line3D {
        x: vec![-0.8, 0.0, 0.8],
        y: vec![-0.8, 0.8, -0.8],
        z: vec![-0.2, 0.6, -0.2],
        color: Color::from_hex("#2b5b84").unwrap(),
        linewidth: 1.8,
        alpha: 1.0,
        label: None,
        linestyle: plotato_style::LineStyle::Solid,
        dash_pattern: None,
        dash_offset: None,
    });

    let png = render_png(&fig, 120.0).unwrap();
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
}

#[test]
fn z_buffer_is_order_independent_for_occluded_planes() {
    let make_fig = |red_first: bool| {
        let mut fig = FigureSpec::subplots(1, 1);
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::ThreeD(Camera3D {
            elev_deg: 20.0,
            azim_deg: -45.0,
            distance: 2.2,
            fov_deg: 38.0,
            orthographic: false,
        });
        ax.config.xlim = Some((-1.0, 1.0));
        ax.config.ylim = Some((-1.0, 1.0));
        ax.config.zlim = Some((-1.0, 1.0));

        // Front plane z = +0.5 (red) vs Back plane z = -0.5 (blue)
        let red = SeriesSpec::Mesh3D {
            vertices: vec![
                [-0.8, -0.8, 0.5],
                [0.8, -0.8, 0.5],
                [0.8, 0.8, 0.5],
                [-0.8, 0.8, 0.5],
            ],
            indices: vec![[0, 1, 2], [0, 2, 3]],
            vertex_colors: None,
            face_color: Color::from_rgba8(220, 40, 40, 255),
            alpha: 1.0,
            label: None,
        };
        let blue = SeriesSpec::Mesh3D {
            vertices: vec![
                [-0.8, -0.8, -0.5],
                [0.8, -0.8, -0.5],
                [0.8, 0.8, -0.5],
                [-0.8, 0.8, -0.5],
            ],
            indices: vec![[0, 1, 2], [0, 2, 3]],
            vertex_colors: None,
            face_color: Color::from_rgba8(35, 95, 220, 255),
            alpha: 1.0,
            label: None,
        };
        if red_first {
            ax.add_series(red).add_series(blue);
        } else {
            ax.add_series(blue).add_series(red);
        }
        fig
    };

    let img_a = render_rgba(&make_fig(true), 100.0).unwrap();
    let img_b = render_rgba(&make_fig(false), 100.0).unwrap();
    assert_eq!(img_a.width, img_b.width);
    assert_eq!(img_a.height, img_b.height);
    // Hardware Z-buffer must produce pixel-identical output regardless of series draw order!
    assert_eq!(img_a.pixels, img_b.pixels);
}
