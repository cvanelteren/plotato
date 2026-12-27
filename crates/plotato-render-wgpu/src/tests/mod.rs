use super::*;
use plotato_layout::solve_layout;
use std::time::Instant;

use plotato_core::{
    AbcConfig, AbcLocation, AnnotationSpec, AxesProjection, BoxGroupData, Camera3D, GuideTarget,
    InsetSpec, Interpolation, LegendLocation, SecondaryAxisSpec, SeriesSpec, Side, StepMode,
    ViolinGroupData,
};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, TextAlign, Theme, pt_to_px};

fn count_non_bg_pixels(img: &RgbaImage, bg: [u8; 4]) -> usize {
    img.pixels
        .chunks_exact(4)
        .filter(|px| {
            (px[0] as i16 - bg[0] as i16).abs() > 3
                || (px[1] as i16 - bg[1] as i16).abs() > 3
                || (px[2] as i16 - bg[2] as i16).abs() > 3
        })
        .count()
}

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

#[test]
fn scissor_clipping_and_text_labels_and_scene_cache_multi_dpi() {
    let mut fig = FigureSpec::subplots(1, 1).with_suptitle("Clip & Text Check");
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
        ax.set_xlabel("Horizontal Axis")
            .set_ylabel("Vertical Label");
        // Line shoots far beyond xlim/ylim; scissor rect must clip it strictly to plot_box.
        ax.add_series(SeriesSpec::Line {
            x: vec![-50.0, 5.0, 50.0],
            y: vec![-50.0, 5.0, 50.0],
            label: None,
            color: Color::from_rgba8(220, 20, 20, 255),
            linewidth: 4.0,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::Hexagon,
            markersize: 6.0,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 0,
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

    let layout = solve_layout(&fig).unwrap();
    let cache = SceneCache::build(&fig, &layout).unwrap();

    let img_lo = cache.render_rgba(72.0).unwrap();
    let img_hi = cache.render_rgba(144.0).unwrap();
    assert_eq!(
        img_lo.width,
        pt_to_px(layout.figure_width_pt, 72.0).round().max(1.0) as u32
    );
    assert_eq!(
        img_lo.height,
        pt_to_px(layout.figure_height_pt, 72.0).round().max(1.0) as u32
    );
    assert_eq!(
        img_hi.width,
        pt_to_px(layout.figure_width_pt, 144.0).round().max(1.0) as u32
    );
    assert_eq!(
        img_hi.height,
        pt_to_px(layout.figure_height_pt, 144.0).round().max(1.0) as u32
    );

    // Verify top-left corner pixel (0,0) in margin stays white (no unclipped red line bleed)
    assert_eq!(&img_hi.pixels[0..4], &[255, 255, 255, 255]);

    // Verify rotated ylabel region actually contains dark text pixels
    let ylabel = layout.axes[0].ylabel.as_ref().unwrap();
    let cx = pt_to_px(ylabel.x, 144.0).round() as i32;
    let cy = pt_to_px(ylabel.y, 144.0).round() as i32;
    let mut dark_text_px = 0usize;
    for py in (cy - 40).max(0)..=(cy + 40).min(img_hi.height as i32 - 1) {
        for px in (cx - 12).max(0)..=(cx + 12).min(img_hi.width as i32 - 1) {
            let idx = ((py as u32 * img_hi.width + px as u32) * 4) as usize;
            if img_hi.pixels[idx] < 200 && img_hi.pixels[idx + 1] < 200 {
                dark_text_px += 1;
            }
        }
    }
    assert!(
        dark_text_px > 20,
        "expected rotated ylabel pixels, found {dark_text_px}"
    );
}

#[test]
fn dark_theme_and_all_marker_shapes() {
    let mut fig = FigureSpec::subplots(1, 1).with_theme(Theme::dark());
    let shapes = [
        MarkerShape::Circle,
        MarkerShape::Square,
        MarkerShape::TriangleUp,
        MarkerShape::TriangleDown,
        MarkerShape::Diamond,
        MarkerShape::Plus,
        MarkerShape::Cross,
        MarkerShape::Star,
        MarkerShape::Hexagon,
    ];
    let ax = fig.axes_mut(0).unwrap();
    for (i, &shape) in shapes.iter().enumerate() {
        ax.add_series(SeriesSpec::Scatter {
            x: vec![i as f64],
            y: vec![(i % 3) as f64 + 1.0],
            sizes: vec![36.0],
            color: Color::from_hex("#d4a03c").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: shape,
            edgecolor: Some(Color::WHITE),
            edgewidth: 0.7,
            alpha: 1.0,
            label: None,
            zorder: i as i32,
            source_len: None,
            source_indices: None,
        });
    }
    let img = render_rgba(&fig, 100.0).unwrap();
    let bg = Theme::dark().figure_facecolor.to_rgba8();
    assert!(count_non_bg_pixels(&img, bg) > 200);
}

#[test]
fn viewport_and_scissor_clamping_never_exceeds_framebuffer() {
    use crate::scene::{rect_to_scissor, rect_to_viewport_and_scissor};
    use plotato_layout::Rect;

    let bad_rects = [
        Rect {
            x: 0.0,
            y: 0.0,
            width: 0.0,
            height: 10.0,
        },
        Rect {
            x: 0.0,
            y: 0.0,
            width: 10.0,
            height: 0.0,
        },
        Rect {
            x: -50.0,
            y: -50.0,
            width: 10.0,
            height: 10.0,
        },
        Rect {
            x: 500.0,
            y: 500.0,
            width: 10.0,
            height: 10.0,
        },
        Rect {
            x: f64::NAN,
            y: 0.0,
            width: 10.0,
            height: 10.0,
        },
        Rect {
            x: 0.0,
            y: f64::INFINITY,
            width: 10.0,
            height: 10.0,
        },
        Rect {
            x: 0.0,
            y: 0.0,
            width: -5.0,
            height: 10.0,
        },
    ];
    for r in bad_rects {
        assert!(rect_to_scissor(r, 150.0, 200, 150).is_none());
        assert!(rect_to_viewport_and_scissor(r, 150.0, 200, 150).is_none());
    }
    assert!(
        rect_to_scissor(
            Rect {
                x: 0.0,
                y: 0.0,
                width: 10.0,
                height: 10.0
            },
            150.0,
            0,
            100
        )
        .is_none()
    );

    // Partially out-of-bounds and boundary rects must clamp strictly within framebuffer
    let edge_rects = [
        Rect {
            x: -10.0,
            y: -10.0,
            width: 100.0,
            height: 80.0,
        },
        Rect {
            x: 80.0,
            y: 50.0,
            width: 200.0,
            height: 200.0,
        },
        Rect {
            x: 95.99,
            y: 71.99,
            width: 5.0,
            height: 5.0,
        },
        Rect {
            x: 0.123456,
            y: 0.654321,
            width: 95.876544,
            height: 71.345679,
        },
    ];
    for r in edge_rects {
        let (vx, vy, vw, vh, sx, sy, sw, sh) =
            rect_to_viewport_and_scissor(r, 150.0, 200, 150).expect("partially visible rect");
        assert!(vx >= 0.0 && vy >= 0.0 && vw > 0.0 && vh > 0.0);
        assert!(vx + vw <= 200.0_f32, "vx={vx} vw={vw} exceeds 200");
        assert!(vy + vh <= 150.0_f32, "vy={vy} vh={vh} exceeds 150");
        assert!(sw > 0 && sh > 0);
        assert!(sx + sw <= 200 && sy + sh <= 150);
    }
}

#[test]
fn multi_subplot_3d_isolated_depth_buffers() {
    let mut fig = FigureSpec::subplots(1, 2).with_suptitle("Dual 3D Subplots");
    // Left subplot: red horizontal plane intersecting blue tilted plane
    {
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.projection = AxesProjection::ThreeD(Camera3D {
            elev_deg: 25.0,
            azim_deg: -45.0,
            distance: 2.3,
            fov_deg: 38.0,
            orthographic: false,
        });
        ax0.set_title("Left 3D");
        ax0.config.xlim = Some((-1.0, 1.0));
        ax0.config.ylim = Some((-1.0, 1.0));
        ax0.config.zlim = Some((-1.0, 1.0));
        ax0.add_series(SeriesSpec::Mesh3D {
            vertices: vec![
                [-0.8, -0.8, 0.0],
                [0.8, -0.8, 0.0],
                [0.8, 0.8, 0.0],
                [-0.8, 0.8, 0.0],
            ],
            indices: vec![[0, 1, 2], [0, 2, 3]],
            vertex_colors: None,
            face_color: Color::from_rgba8(220, 40, 40, 255),
            alpha: 1.0,
            label: None,
        });
        ax0.add_series(SeriesSpec::Mesh3D {
            vertices: vec![
                [-0.8, -0.8, -0.8],
                [0.8, -0.8, 0.8],
                [0.8, 0.8, 0.8],
                [-0.8, 0.8, -0.8],
            ],
            indices: vec![[0, 1, 2], [0, 2, 3]],
            vertex_colors: None,
            face_color: Color::from_rgba8(35, 95, 220, 255),
            alpha: 1.0,
            label: None,
        });
    }
    // Right subplot: green wave surface with different camera
    {
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.projection = AxesProjection::ThreeD(Camera3D {
            elev_deg: 40.0,
            azim_deg: 35.0,
            distance: 2.4,
            fov_deg: 38.0,
            orthographic: false,
        });
        ax1.set_title("Right 3D");
        let n = 8usize;
        let xs: Vec<f64> = (0..n)
            .map(|i| -1.0 + 2.0 * (i as f64 / (n - 1) as f64))
            .collect();
        let ys = xs.clone();
        let mut zs = Vec::with_capacity(n * n);
        for &y in &ys {
            for &x in &xs {
                zs.push((x * 2.0).sin() * (y * 2.0).cos());
            }
        }
        ax1.add_series(SeriesSpec::Surface3D {
            x: xs,
            y: ys,
            z: zs,
            nrows: n,
            ncols: n,
            colormap: "Viridis".into(),
            vmin: None,
            vmax: None,
            wireframe: true,
            alpha: 1.0,
            label: None,
            vertex_colors: None,
        });
    }

    let dpi = 100.0;
    let layout = solve_layout(&fig).unwrap();
    let img = render_rgba_with_layout(&fig, &layout, dpi).unwrap();

    // Both left and right 3D plot boxes must contain rendered non-background geometry
    for al in &layout.axes {
        let pb = al.plot_box;
        let x0 = pt_to_px(pb.x, dpi).floor() as u32;
        let y0 = pt_to_px(pb.y, dpi).floor() as u32;
        let x1 = (pt_to_px(pb.right(), dpi).ceil() as u32).min(img.width);
        let y1 = (pt_to_px(pb.bottom(), dpi).ceil() as u32).min(img.height);
        let mut colored = 0usize;
        for py in y0..y1 {
            for px in x0..x1 {
                let idx = ((py * img.width + px) * 4) as usize;
                let (r, g, b) = (img.pixels[idx], img.pixels[idx + 1], img.pixels[idx + 2]);
                if r.abs_diff(g) > 25 || g.abs_diff(b) > 25 || r.abs_diff(b) > 25 {
                    colored += 1;
                }
            }
        }
        assert!(
            colored > 150,
            "3D subplot {} missing rendered color pixels (found {colored})",
            al.axes_id
        );
    }
}

#[test]
fn nan_inf_empty_and_extreme_dashed_line_safety() {
    let mut fig = FigureSpec::subplots(1, 2);
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
        // Extreme off-screen dashed line (must clip and finish immediately without OOM/hang)
        ax.add_series(SeriesSpec::Line {
            x: vec![-1e9, 5.0, 1e9, f64::NAN, f64::INFINITY],
            y: vec![-1e9, 5.0, 1e9, f64::NAN, f64::NEG_INFINITY],
            label: None,
            color: Color::from_hex("#2b5b84").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Dashed,
            marker: MarkerShape::Circle,
            markersize: 4.0,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        // Scatter with mismatched shorter `sizes` slice and NaN entries
        ax.add_series(SeriesSpec::Scatter {
            x: vec![1.0, 2.0, 3.0, f64::NAN, 5.0],
            y: vec![2.0, f64::INFINITY, 4.0, 5.0, 6.0],
            sizes: vec![16.0, 25.0], // intentionally shorter than x.len()
            color: Color::from_hex("#c85a32").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: f32::NAN,
            label: None,
            zorder: 1,
            source_len: None,
            source_indices: None,
        });
        // Empty series
        ax.add_series(SeriesSpec::Line {
            x: vec![],
            y: vec![],
            label: None,
            color: Color::BLACK,
            linewidth: 1.0,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 0.0,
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
    }
    {
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.projection = AxesProjection::ThreeD(Camera3D::default());
        ax1.add_series(SeriesSpec::Scatter3D {
            x: vec![0.0, 1.0, f64::NAN, 2.0],
            y: vec![0.0, 1.0, 1.0, f64::INFINITY],
            z: vec![0.0, 1.0, 1.0, 2.0],
            sizes: vec![16.0, 25.0], // intentionally shorter than x.len()
            color: Color::from_hex("#2a7b76").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            alpha: 1.0,
            label: None,
        });
    }

    let png = render_png(&fig, 96.0).unwrap();
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
}

#[test]
fn swappable_fast_vs_quality_backends() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(
        0,
        vec![0.0, 1.0, 2.0, 3.0],
        vec![1.0, 3.0, 2.0, 4.0],
        Some("Line"),
    )
    .unwrap();
    fig.add_scatter(0, vec![0.5, 1.5, 2.5], vec![2.0, 2.8, 3.2], Some("Pts"))
        .unwrap();

    let fast = WgpuFastBackend;
    let quality = WgpuQualityBackend;
    assert_eq!(fast.kind(), BackendKind::WgpuFast);
    assert_eq!(fast.name(), "wgpu-fast");
    assert_eq!(quality.kind(), BackendKind::WgpuQuality);
    assert_eq!(quality.name(), "wgpu-quality");

    let opts = RenderOptions::fast(120.0);
    let out_fast = fast.render(&fig, &opts).unwrap();
    let out_quality = quality.render(&fig, &opts).unwrap();

    let RenderOutput::Png(png_fast) = out_fast else {
        panic!("expected RenderOutput::Png from WgpuFastBackend");
    };
    let RenderOutput::Png(png_quality) = out_quality else {
        panic!("expected RenderOutput::Png from WgpuQualityBackend");
    };
    assert_eq!(&png_fast[..8], b"\x89PNG\r\n\x1a\n");
    assert_eq!(&png_quality[..8], b"\x89PNG\r\n\x1a\n");
    assert!(png_fast.len() > 200);
    assert!(png_quality.len() > 200);

    let rgba_fast = render_rgba_with_options(&fig, &RenderOptions::fast(120.0)).unwrap();
    let rgba_quality = render_rgba_with_options(&fig, &RenderOptions::quality(120.0)).unwrap();
    assert_eq!(rgba_fast.width, rgba_quality.width);
    assert_eq!(rgba_fast.height, rgba_quality.height);
    assert!(count_non_bg_pixels(&rgba_fast, [255, 255, 255, 255]) > 300);
    assert!(count_non_bg_pixels(&rgba_quality, [255, 255, 255, 255]) > 300);

    // Caller-supplied RenderOptions fields are preserved by both backends
    let custom_opts = RenderOptions {
        dpi: 120.0,
        msaa: false,
        decimate_lines: false,
        instanced_markers: false,
    };
    assert_eq!(normalize_render_options(&fig, &custom_opts), custom_opts);

    let fallback_dpi_opts = RenderOptions {
        dpi: f64::NAN,
        msaa: true,
        decimate_lines: false,
        instanced_markers: false,
    };
    assert_eq!(
        normalize_render_options(&fig, &fallback_dpi_opts),
        RenderOptions {
            dpi: fig.dpi,
            msaa: true,
            decimate_lines: false,
            instanced_markers: false,
        }
    );

    let RenderOutput::Png(custom_fast) = fast.render(&fig, &custom_opts).unwrap() else {
        panic!("expected RenderOutput::Png");
    };
    let RenderOutput::Png(custom_quality) = quality.render(&fig, &custom_opts).unwrap() else {
        panic!("expected RenderOutput::Png");
    };
    assert_eq!(custom_fast, custom_quality);
}

#[test]
fn gpu_instanced_10k_scatter_single_draw_call_and_zero_poly_tessellation() {
    let mut fig_empty = FigureSpec::subplots(1, 1);
    fig_empty
        .axes_mut(0)
        .unwrap()
        .set_xlim(0.0, 1.0)
        .set_ylim(0.0, 1.0);
    let layout_empty = solve_layout(&fig_empty).unwrap();
    let cache_empty =
        SceneCache::build_with_options(&fig_empty, &layout_empty, &RenderOptions::fast(120.0))
            .unwrap();

    let n = 10_000usize;
    let xs: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
    let ys: Vec<f64> = (0..n)
        .map(|i| 0.5 + 0.4 * ((i as f64 * 0.037).sin()))
        .collect();
    let cs: Vec<f64> = xs.clone();

    let mut fig = FigureSpec::subplots(1, 1);
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.set_xlim(0.0, 1.0).set_ylim(0.0, 1.0);
        ax.add_series(SeriesSpec::Scatter {
            x: xs,
            y: ys,
            sizes: vec![12.0],
            color: Color::from_hex("#2b5b84").unwrap(),
            c_values: Some(cs),
            colormap: Some("Viridis".into()),
            vmin: Some(0.0),
            vmax: Some(1.0),
            marker: MarkerShape::Diamond,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.4,
            alpha: 0.85,
            label: Some("10k".into()),
            zorder: 1,
            source_len: None,
            source_indices: None,
        });
    }

    let layout = solve_layout(&fig).unwrap();
    let opts = RenderOptions::fast(120.0);
    let cache = SceneCache::build_with_options(&fig, &layout, &opts).unwrap();

    // Zero CPU polygon tessellation for scatter points!
    assert_eq!(cache.vertices_2d.len(), cache_empty.vertices_2d.len());
    assert_eq!(cache.marker_instances.len(), n);
    let marker_batches: Vec<_> = cache
        .items
        .iter()
        .filter_map(|it| match it {
            SceneItem::BatchMarkers(bm) => Some(bm),
            _ => None,
        })
        .collect();
    assert_eq!(marker_batches.len(), 1);
    assert_eq!(marker_batches[0].instance_range, 0..(n as u32));

    let img = cache.render_rgba_with_msaa(120.0, opts.msaa).unwrap();
    assert!(count_non_bg_pixels(&img, [255, 255, 255, 255]) > 1500);

    // Also test all 9 SDF marker shapes under instanced mode (1x and 4x MSAA)
    let mut fig_shapes = FigureSpec::subplots(1, 1);
    let shapes = [
        MarkerShape::Circle,
        MarkerShape::Square,
        MarkerShape::Diamond,
        MarkerShape::TriangleUp,
        MarkerShape::TriangleDown,
        MarkerShape::Plus,
        MarkerShape::Cross,
        MarkerShape::Star,
        MarkerShape::Hexagon,
    ];
    let ax_s = fig_shapes.axes_mut(0).unwrap();
    for (i, &shape) in shapes.iter().enumerate() {
        ax_s.add_series(SeriesSpec::Scatter {
            x: vec![i as f64],
            y: vec![1.0],
            sizes: vec![64.0],
            color: Color::from_hex("#c85a32").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: shape,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.8,
            alpha: 1.0,
            label: None,
            zorder: i as i32,
            source_len: None,
            source_indices: None,
        });
    }
    let img_1x = render_rgba_with_options(&fig_shapes, &RenderOptions::fast(100.0)).unwrap();
    let img_4x = render_rgba_with_options(&fig_shapes, &RenderOptions::quality(100.0)).unwrap();
    assert!(count_non_bg_pixels(&img_1x, [255, 255, 255, 255]) > 400);
    assert!(count_non_bg_pixels(&img_4x, [255, 255, 255, 255]) > 400);
}

#[test]
fn decimate_100k_line_preserves_spikes_and_reduces_vertices() {
    let n = 100_000usize;
    let xs: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
    let mut ys: Vec<f64> = vec![0.0; n];
    // Inject a sharp spike in the middle and a sharp trough near 0.75
    ys[n / 2] = 10.0;
    ys[(3 * n) / 4] = -10.0;

    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, xs, ys, Some("100k")).unwrap();
    let layout = solve_layout(&fig).unwrap();
    let pb = layout.axes[0].plot_box;
    let dpi = 120.0;
    let plot_width_px = pt_to_px(pb.width, dpi).ceil() as usize;

    let cache_dec =
        SceneCache::build_with_options(&fig, &layout, &RenderOptions::fast(dpi)).unwrap();
    let cache_full = SceneCache::build_with_options(
        &fig,
        &layout,
        &RenderOptions {
            dpi,
            msaa: false,
            decimate_lines: false,
            instanced_markers: true,
        },
    )
    .unwrap();

    // Decimated vertex buffer is orders of magnitude smaller than 100k full polyline (~400k verts)
    assert!(
        cache_dec.vertices_2d.len() < plot_width_px * 16 + 200,
        "expected decimated vertices << {}, got {}",
        plot_width_px * 16 + 200,
        cache_dec.vertices_2d.len()
    );
    assert!(cache_full.vertices_2d.len() > 200_000);

    let img = cache_dec.render_rgba_with_msaa(dpi, false).unwrap();
    // Verify the sharp upward spike at y=10 near the top of plot_box is rendered!
    let cx = pt_to_px(pb.center_x(), dpi).round() as u32;
    let top_y = pt_to_px(pb.y + 4.0, dpi).round() as u32;
    let bot_y = pt_to_px(pb.y + pb.height * 0.35, dpi).round() as u32;
    let mut spike_px = 0usize;
    for py in top_y..=bot_y {
        for px in (cx.saturating_sub(4))..=(cx + 4).min(img.width - 1) {
            let idx = ((py * img.width + px) * 4) as usize;
            if img.pixels[idx] < 230 || img.pixels[idx + 1] < 230 || img.pixels[idx + 2] < 230 {
                spike_px += 1;
            }
        }
    }
    assert!(
        spike_px > 5,
        "expected min/max decimation to preserve vertical spike, found {spike_px} px"
    );
}

#[test]
fn polar_geo_robinson_and_globe3d_render_cleanly() {
    use plotato_core::GeoProjection;
    use std::f64::consts::TAU;

    let mut fig = FigureSpec::subplots(1, 3).with_suptitle("Polar, Geo & Globe3D");

    // 0: Polar
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::Polar;
        ax.set_title("Polar");
        let th: Vec<f64> = (0..=64).map(|i| TAU * (i as f64 / 64.0)).collect();
        let r: Vec<f64> = th.iter().map(|&t| 1.0 + 0.5 * (3.0 * t).cos()).collect();
        ax.add_series(SeriesSpec::FillBetween {
            x: th.clone(),
            y1: vec![0.2; th.len()],
            y2: r.clone(),
            color: Color::from_hex("#2b5b84").unwrap(),
            alpha: 0.25,
            edgecolor: None,
            edgewidth: 0.0,
            label: None,
            hatch: HatchPattern::None,
            zorder: 0,
        });
        ax.add_series(SeriesSpec::Line {
            x: th,
            y: r,
            label: None,
            color: Color::from_hex("#2b5b84").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 0.0,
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
        ax.add_series(SeriesSpec::Bar {
            positions: vec![0.5, 2.0, 4.0],
            heights: vec![0.8, 1.2, 0.6],
            bottoms: None,
            width: 0.35,
            horizontal: false,
            color: Color::from_hex("#c85a32").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.5,
            alpha: 0.6,
            label: None,
            category_labels: None,
            hatch: HatchPattern::None,
            zorder: 2,
        });
        ax.add_series(SeriesSpec::Scatter {
            x: vec![0.0, 1.57, 3.14],
            y: vec![1.5, 1.0, 0.5],
            sizes: vec![24.0],
            color: Color::from_hex("#2a7b76").unwrap(),
            c_values: None,
            colormap: None,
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
    }

    // 1: Geo Robinson
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.projection = AxesProjection::Geo {
            projection: GeoProjection::Robinson,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_hex("#cde5f5").unwrap()),
            land_color: Some(Color::from_hex("#d9d2c5").unwrap()),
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
        ax.set_title("Robinson Map");
        ax.add_series(SeriesSpec::Line {
            x: vec![-74.0, -0.1, 139.7],
            y: vec![40.7, 51.5, 35.7],
            label: None,
            color: Color::from_hex("#c85a32").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Dashed,
            marker: MarkerShape::None,
            markersize: 0.0,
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
            x: vec![-74.0, -0.1, 139.7, 151.2],
            y: vec![40.7, 51.5, 35.7, -33.9],
            sizes: vec![28.0],
            color: Color::from_hex("#2b5b84").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Star,
            edgecolor: Some(Color::WHITE),
            edgewidth: 0.5,
            alpha: 1.0,
            label: None,
            zorder: 3,
            source_len: None,
            source_indices: None,
        });
        ax.add_series(SeriesSpec::Quiver {
            x: vec![-30.0, 60.0],
            y: vec![15.0, -15.0],
            u: vec![10.0, -10.0],
            v: vec![5.0, 8.0],
            color: Color::from_hex("#2a7b76").unwrap(),
            scale: None,
            linewidth: 1.0,
            head_length: 4.0,
            head_width: 3.0,
            alpha: 1.0,
            label: None,
            zorder: 4,
        });
    }

    // 2: Globe3D (Hardware Z-buffer)
    {
        let ax = fig.axes_mut(2).unwrap();
        ax.projection = AxesProjection::Globe3D {
            camera: Camera3D {
                elev_deg: 20.0,
                azim_deg: 15.0,
                distance: 2.2,
                fov_deg: 38.0,
                orthographic: false,
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::from_hex("#4a89bd").unwrap(),
            land_color: Color::from_hex("#87a96b").unwrap(),
            show_borders: false,
            show_rivers: false,
        };
        ax.set_title("3D Globe");
        ax.add_series(SeriesSpec::Scatter {
            x: vec![0.0, 15.0, -74.0],
            y: vec![51.5, 48.0, 40.7],
            sizes: vec![36.0],
            color: Color::from_hex("#c85a32").unwrap(),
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
        ax.add_series(SeriesSpec::Line {
            x: vec![-74.0, -40.0, 0.0, 30.0],
            y: vec![40.7, 48.0, 51.5, 30.0],
            label: None,
            color: Color::from_hex("#d4a03c").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 0.0,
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

    let layout = solve_layout(&fig).unwrap();
    let img = render_rgba_with_options(&fig, &RenderOptions::fast(110.0)).unwrap();
    for al in &layout.axes {
        let pb = al.plot_box;
        let x0 = pt_to_px(pb.x, 110.0).floor() as u32;
        let y0 = pt_to_px(pb.y, 110.0).floor() as u32;
        let x1 = (pt_to_px(pb.right(), 110.0).ceil() as u32).min(img.width);
        let y1 = (pt_to_px(pb.bottom(), 110.0).ceil() as u32).min(img.height);
        let mut non_white = 0usize;
        for py in y0..y1 {
            for px in x0..x1 {
                let idx = ((py * img.width + px) * 4) as usize;
                if img.pixels[idx] < 250 || img.pixels[idx + 1] < 250 || img.pixels[idx + 2] < 250 {
                    non_white += 1;
                }
            }
        }
        assert!(
            non_white > 400,
            "subplot {} appears empty (non_white={non_white})",
            al.axes_id
        );
    }
}

#[test]
fn twin_axes_panels_hexbin_stem_pie_streamplot_patches_and_mathtext() {
    use plotato_core::{AxesSpec, ColorNorm, GridCell, PanelSpec, PatchSpec};

    let mut fig =
        FigureSpec::subplots(2, 2).with_suptitle(r"Suite: $\alpha^2 + \beta_0 \le \infty$");

    // Subplot 0: twin_x + twin_y + panel + mathtext + ColorNorm::Log colorbar
    {
        let mut tx = AxesSpec::new(
            100,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        tx.set_ylabel(r"Twin Y ($\mu$m)");
        tx.add_line(
            vec![0.0, 1.0, 2.0, 3.0],
            vec![100.0, 250.0, 180.0, 400.0],
            Some("TwinX"),
            &Theme::ultraplot(),
        );

        let mut ty = AxesSpec::new(
            101,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        ty.set_xlabel("Top X");
        ty.add_line(
            vec![10.0, 20.0, 30.0],
            vec![1.0, 2.0, 1.5],
            Some("TwinY"),
            &Theme::ultraplot(),
        );

        let mut panel_ax = AxesSpec::new(
            102,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        panel_ax.set_xlabel("Hist");
        panel_ax.add_histogram(
            vec![0.5, 1.0, 1.1, 1.5, 2.0, 2.2, 2.8],
            4,
            None,
            &Theme::ultraplot(),
        );

        let ax = fig.axes_mut(0).unwrap();
        ax.set_title(r"$\Delta E$ & Twins")
            .set_xlabel(r"$x_0$ (m)")
            .set_ylabel(r"$\gamma$ (s$^{-1}$)");
        ax.add_line(
            vec![0.0, 1.0, 2.0, 3.0],
            vec![1.0, 2.5, 1.8, 3.2],
            Some("Main"),
            &Theme::ultraplot(),
        );
        ax.twin_x = Some(Box::new(tx));
        ax.twin_y = Some(Box::new(ty));
        ax.panels.push(PanelSpec {
            side: Side::Right,
            width_pt: 32.0,
            pad_pt: 6.0,
            axes: Box::new(panel_ax),
            share: true,
        });
    }

    // Subplot 1: HexBin with ColorNorm::Log + Log colorbar
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.set_title("HexBin LogNorm");
        ax.config.color_norm = ColorNorm::Log;
        let mut hx = Vec::new();
        let mut hy = Vec::new();
        for i in 0..400 {
            let t = i as f64 * 0.13;
            hx.push((t.sin() * (i as f64 / 400.0)) * 2.0);
            hy.push((t.cos() * (i as f64 / 400.0)) * 2.0);
        }
        ax.add_series(SeriesSpec::HexBin {
            x: hx,
            y: hy,
            gridsize: 8,
            colormap: "Fire".into(),
            vmin: Some(1.0),
            vmax: Some(20.0),
            norm: ColorNorm::Log,
            alpha: 0.95,
            label: None,
            zorder: 1,
        });
        fig.add_colorbar(
            GuideTarget::Axes(1),
            Side::Right,
            "Fire",
            1.0,
            20.0,
            Some("Count"),
        );
    }

    // Subplot 2: Stem + all 8 PatchSpec variants
    {
        let ax = fig.axes_mut(2).unwrap();
        ax.set_title("Stem & Patches");
        ax.set_xlim(-0.5, 5.5).set_ylim(-1.0, 4.5);
        ax.add_series(SeriesSpec::Stem {
            x: vec![0.5, 1.5, 2.5, 3.5, 4.5],
            y: vec![1.2, 2.8, 1.9, 3.4, 2.1],
            baseline: 0.0,
            line_color: Color::from_hex("#2b5b84").unwrap(),
            marker_color: Color::from_hex("#c85a32").unwrap(),
            linewidth: 1.3,
            markersize: 5.5,
            alpha: 1.0,
            label: Some("Stems".into()),
            zorder: 2,
        });
        ax.add_patch(PatchSpec::HLine {
            y: 2.0,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::from_hex("#7a8288").unwrap(),
            linewidth: 1.0,
            linestyle: LineStyle::Dashed,
            alpha: 0.8,
            label: None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::VLine {
            x: 2.5,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::from_hex("#7a8288").unwrap(),
            linewidth: 1.0,
            linestyle: LineStyle::Dotted,
            alpha: 0.8,
            label: None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::HSpan {
            ymin: 0.2,
            ymax: 0.8,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::from_hex("#2a7b76").unwrap(),
            alpha: 0.15,
            edgecolor: None,
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::VSpan {
            xmin: 1.0,
            xmax: 2.0,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::from_hex("#d4a03c").unwrap(),
            alpha: 0.15,
            edgecolor: None,
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Rect {
            x: 3.0,
            y: 0.4,
            width: 0.8,
            height: 0.8,
            facecolor: Color::from_hex("#7e5a82").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.5,
            hatch: HatchPattern::None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Circle {
            cx: 1.0,
            cy: 3.3,
            radius: 0.45,
            facecolor: Color::from_hex("#d4a03c").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.6,
            hatch: HatchPattern::None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Polygon {
            points: vec![[3.8, 2.8], [4.6, 3.6], [4.2, 3.9], [3.5, 3.4]],
            facecolor: Color::from_hex("#2a7b76").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.5,
            hatch: HatchPattern::None,
            zorder: None,
            exclude_from_bounds: false,
        });
        ax.add_patch(PatchSpec::Arrow {
            x: 3.5,
            y: 3.4,
            xytext: [2.2, 3.9],
            text: Some("Peak".into()),
            color: Color::from_hex("#22252A").unwrap(),
            linewidth: 1.1,
            head_length: 4.5,
            head_width: 3.0,
            font_size: Some(8.0),
            clip_text: None,
            clip_ha: None,
            clip_va: None,
            clip_pad_pt: None,
            zorder: None,
            clip_rotation_deg: None,
            clip_bold: false,
            clip_italic: false,
            clip_linespacing: None,
        });
    }

    // Subplot 3: Pie + StreamPlot (wait: test Pie & StreamPlot in 2 separate subplots by expanding to 2x3 or using 2 figures)
    {
        let ax = fig.axes_mut(3).unwrap();
        ax.set_title("StreamPlot");
        let g = 10usize;
        let xs: Vec<f64> = (0..g)
            .map(|i| -1.0 + 2.0 * (i as f64 / (g - 1) as f64))
            .collect();
        let ys = xs.clone();
        let mut u = Vec::with_capacity(g * g);
        let mut v = Vec::with_capacity(g * g);
        for &yv in &ys {
            for &xv in &xs {
                u.push(-yv);
                v.push(xv);
            }
        }
        ax.add_series(SeriesSpec::StreamPlot {
            x: xs,
            y: ys,
            u,
            v,
            nrows: g,
            ncols: g,
            density: 0.6,
            color: None,
            colormap: Some("Viridis".into()),
            linewidth: 1.1,
            arrow_size: 1.0,
            alpha: 1.0,
            label: Some("Vortex".into()),
            zorder: 1,
            vmin: None,
            vmax: None,
            linewidth_range: None,
            linewidth_field: None,
        });
    }

    let img = render_rgba_with_options(&fig, &RenderOptions::fast(110.0)).unwrap();
    assert!(count_non_bg_pixels(&img, [255, 255, 255, 255]) > 4000);
    let png = encode_png(&img).unwrap();
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

    // Pie standalone figure
    let mut fig_pie = FigureSpec::subplots(1, 1);
    {
        let ax = fig_pie.axes_mut(0).unwrap();
        ax.set_title("Pie Chart");
        ax.add_series(SeriesSpec::Pie {
            values: vec![35.0, 25.0, 20.0, 20.0],
            labels: vec![
                "Alpha".into(),
                "Beta".into(),
                "Gamma".into(),
                "Delta".into(),
            ],
            colors: vec![],
            explode: vec![0.08, 0.0, 0.0, 0.0],
            start_angle_deg: 90.0,
            show_pct: true,
            alpha: 1.0,
            zorder: 1,
        });
    }
    let pie_img = render_rgba_with_options(&fig_pie, &RenderOptions::quality(110.0)).unwrap();
    assert!(count_non_bg_pixels(&pie_img, [255, 255, 255, 255]) > 2000);
}

#[test]
fn wide_aspect_circle_markers_stay_circular_and_decimation_handles_edge_cases() {
    use crate::tessellate::{DataMapper2D, decimate_line_minmax};
    use plotato_core::{ColorNorm, ScaleKind};
    use plotato_layout::Rect;

    // 1. Wide 8x2 inch figure: instanced SDF circle must have equal pixel width and height
    let mut fig = FigureSpec::subplots(1, 1).with_size_in(8.0, 2.0);
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
        ax.add_series(SeriesSpec::Scatter {
            x: vec![5.0],
            y: vec![5.0],
            sizes: vec![400.0], // diameter 20pt -> radius 10pt
            color: Color::from_rgba8(220, 20, 20, 255),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 1,
            source_len: None,
            source_indices: None,
        });
        // Also verify TwoSlope colorbar renders cleanly on GPU
        ax.config.color_norm = ColorNorm::TwoSlope { vcenter: 0.0 };
    }
    fig.add_colorbar(
        GuideTarget::Axes(0),
        Side::Right,
        "BuRd",
        -1.0,
        3.0,
        Some("Delta"),
    );

    let img = render_rgba_with_options(&fig, &RenderOptions::fast(144.0)).unwrap();
    let mut min_x = u32::MAX;
    let mut max_x = 0u32;
    let mut min_y = u32::MAX;
    let mut max_y = 0u32;
    for py in 0..img.height {
        for px in 0..img.width {
            let idx = ((py * img.width + px) * 4) as usize;
            let r = img.pixels[idx];
            let g = img.pixels[idx + 1];
            let b = img.pixels[idx + 2];
            // Isolate the red scatter circle (not the colorbar)
            if px < img.width * 3 / 4 && r > 180 && g < 80 && b < 80 {
                min_x = min_x.min(px);
                max_x = max_x.max(px);
                min_y = min_y.min(py);
                max_y = max_y.max(py);
            }
        }
    }
    assert!(max_x > min_x && max_y > min_y, "circle marker not found");
    let w = (max_x - min_x + 1) as i32;
    let h = (max_y - min_y + 1) as i32;
    assert!(
        (w - h).abs() <= 2,
        "circle marker distorted on 4:1 aspect figure: width={w}px, height={h}px"
    );

    // 2. decimate_line_minmax rejects non-monotonic and NaN lines cleanly,
    //    and picks the exact entering anchor when duplicate x values lie left of plot_box
    let pb = Rect::new(10.0, 10.0, 50.0, 50.0);
    let mapper = DataMapper2D {
        plot_box: pb,
        x_bounds: (2.0, 8.0),
        y_bounds: (0.0, 10.0),
        xscale: &ScaleKind::Linear,
        yscale: &ScaleKind::Linear,
        invert_x: false,
        invert_y: false,
    };
    let n = 500usize;
    let mut non_mono_x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.1).sin() * 5.0 + 5.0).collect();
    let y_vals: Vec<f64> = (0..n).map(|i| (i % 10) as f64).collect();
    assert!(decimate_line_minmax(&non_mono_x, &y_vals, &mapper, 72.0).is_none());

    non_mono_x = (0..n).map(|i| i as f64 * 0.02).collect();
    let mut nan_y = y_vals.clone();
    nan_y[10] = f64::NAN;
    assert!(decimate_line_minmax(&non_mono_x, &nan_y, &mapper, 72.0).is_none());

    // Duplicate x=0.0 outside left boundary with y=0.0 then y=10.0: anchor must be y=10.0 (py = pb.y = 10.0)
    let mut x_dup = vec![0.0, 0.0];
    let mut y_dup = vec![0.0, 10.0];
    for i in 0..300 {
        x_dup.push(2.0 + 6.0 * (i as f64 / 299.0));
        y_dup.push(5.0);
    }
    let dec = decimate_line_minmax(&x_dup, &y_dup, &mapper, 72.0).unwrap();
    assert!(
        (dec[0].1 - pb.y).abs() < 1e-6,
        "expected entering anchor at y=10.0 (py=10.0), got {:?}",
        dec[0]
    );
}

#[test]
fn globe3d_textured_shader_horizon_ring_and_multi_subplot_depth() {
    let mut fig = FigureSpec::subplots(1, 2).with_suptitle("Dual Globes");

    // Subplot 0: Perspective globe centered on Atlantic/Europe with default-transparent fallback
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::Globe3D {
            camera: Camera3D {
                elev_deg: 25.0,
                azim_deg: 10.0,
                distance: 2.2,
                fov_deg: 38.0,
                orthographic: false,
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::TRANSPARENT,
            land_color: Color::TRANSPARENT,
            show_borders: false,
            show_rivers: false,
        };
        ax.add_series(SeriesSpec::Line {
            x: vec![-74.0, -40.0, 0.0, 20.0],
            y: vec![40.7, 45.0, 51.5, 48.0],
            label: None,
            color: Color::from_hex("#c85a32").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 0.0,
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
        ax.add_series(SeriesSpec::Scatter {
            x: vec![0.0, -74.0],
            y: vec![51.5, 40.7],
            sizes: vec![30.0],
            color: Color::from_hex("#c85a32").unwrap(),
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
    }

    // Subplot 1: Orthographic globe with explicit ocean/land colors
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.projection = AxesProjection::Globe3D {
            camera: Camera3D {
                elev_deg: 15.0,
                azim_deg: 110.0,
                distance: 2.5,
                fov_deg: 38.0,
                orthographic: true,
            },
            show_coastlines: true,
            show_graticules: false,
            ocean_color: Color::from_hex("#DCEBF7").unwrap(),
            land_color: Color::from_hex("#D5DEC8").unwrap(),
            show_borders: false,
            show_rivers: false,
        };
    }

    let layout = solve_layout(&fig).unwrap();
    let cache =
        SceneCache::build_with_options(&fig, &layout, &RenderOptions::quality(110.0)).unwrap();
    let globe_batches = cache
        .items
        .iter()
        .filter(|it| matches!(it, SceneItem::BatchGlobe(_)))
        .count();
    assert_eq!(globe_batches, 2, "expected 2 BatchGlobe items");

    for msaa in [false, true] {
        let img = cache.render_rgba_with_msaa(110.0, msaa).unwrap();
        for al in &layout.axes {
            let pb = al.plot_box;
            let x0 = pt_to_px(pb.x, 110.0).floor() as u32;
            let y0 = pt_to_px(pb.y, 110.0).floor() as u32;
            let x1 = (pt_to_px(pb.right(), 110.0).ceil() as u32).min(img.width);
            let y1 = (pt_to_px(pb.bottom(), 110.0).ceil() as u32).min(img.height);
            let mut non_white = 0usize;
            let mut distinct_bright = 0usize;
            for py in y0..y1 {
                for px in x0..x1 {
                    let idx = ((py * img.width + px) * 4) as usize;
                    let r = img.pixels[idx];
                    let g = img.pixels[idx + 1];
                    let b = img.pixels[idx + 2];
                    if r < 250 || g < 250 || b < 250 {
                        non_white += 1;
                        if r > 170 && g > 170 && b > 170 {
                            distinct_bright += 1;
                        }
                    }
                }
            }
            assert!(
                non_white > 1000 && distinct_bright > 800,
                "globe subplot {} (msaa={msaa}) should render bright textured sphere (non_white={non_white}, bright={distinct_bright})",
                al.axes_id
            );
        }
    }
}

#[test]
fn streamplot_arrowhead_proportions_and_short_streamline_threshold() {
    use crate::tessellate::{DataMapper2D, MeshBuilder2D};
    use crate::tessellate_v2::tessellate_streamplot;
    use plotato_core::{ColorNorm, ScaleKind};
    use plotato_layout::Rect;

    // Helper: run tessellate_streamplot with given plot_box size and arrow_size,
    // returning (total_triangle_count, body_triangle_count_without_arrows)
    let run_case = |box_size_pt: f64, arrow_size: f64| -> usize {
        let pb = Rect::new(0.0, 0.0, box_size_pt, box_size_pt);
        let mapper = DataMapper2D {
            plot_box: pb,
            x_bounds: (-1.0, 1.0),
            y_bounds: (-1.0, 1.0),
            xscale: &ScaleKind::Linear,
            yscale: &ScaleKind::Linear,
            invert_x: false,
            invert_y: false,
        };
        let g = 8usize;
        let xs: Vec<f64> = (0..g)
            .map(|i| -1.0 + 2.0 * (i as f64 / (g - 1) as f64))
            .collect();
        let ys = xs.clone();
        let u = vec![1.0; g * g];
        let v = vec![0.0; g * g];
        let spec = FigureSpec::default();
        let mut b2 = MeshBuilder2D::new(200.0, 200.0);
        tessellate_streamplot(
            &mut b2,
            &spec,
            &xs,
            &ys,
            &u,
            &v,
            g,
            g,
            0.5,
            Some(Color::from_hex("#2b5b84").unwrap()),
            None,
            1.0,
            arrow_size,
            1.0,
            None,
            None,
            None,
            None,
            &ColorNorm::Linear,
            &mapper,
            &Theme::ultraplot(),
        )
        .unwrap();
        b2.indices.len() / 3
    };

    // Tiny 8x8 pt plot box -> every streamline < 12.0 pt, so ZERO arrowheads should be added
    let tris_tiny_no_arrow = run_case(8.0, 0.0);
    let tris_tiny_with_arrow = run_case(8.0, 4.0);
    assert_eq!(
        tris_tiny_no_arrow, tris_tiny_with_arrow,
        "streamlines shorter than 12pt must not emit arrowheads"
    );

    // Normal 200x200 pt plot box -> each streamline >= 12.0 pt emits exactly 1 triangle (3 verts)
    let tris_normal_no_arrow = run_case(200.0, 0.0);
    let tris_normal_with_arrow = run_case(200.0, 100.0);
    assert!(tris_normal_with_arrow > tris_normal_no_arrow);

    // Verify clamped arrowhead size even with huge arrow_size=100.0:
    // head_len is clamped to 6.5pt, head_w = 6.5 * 0.62 = 4.03pt
    let pb = Rect::new(0.0, 0.0, 200.0, 200.0);
    let mapper = DataMapper2D {
        plot_box: pb,
        x_bounds: (-1.0, 1.0),
        y_bounds: (-1.0, 1.0),
        xscale: &ScaleKind::Linear,
        yscale: &ScaleKind::Linear,
        invert_x: false,
        invert_y: false,
    };
    let g = 8usize;
    let xs: Vec<f64> = (0..g)
        .map(|i| -1.0 + 2.0 * (i as f64 / (g - 1) as f64))
        .collect();
    let ys = xs.clone();
    let u = vec![1.0; g * g];
    let v = vec![0.0; g * g];
    let spec = FigureSpec::default();
    let mut b2_base = MeshBuilder2D::new(200.0, 200.0);
    tessellate_streamplot(
        &mut b2_base,
        &spec,
        &xs,
        &ys,
        &u,
        &v,
        g,
        g,
        0.5,
        Some(Color::from_hex("#2b5b84").unwrap()),
        None,
        1.0,
        0.0,
        1.0,
        None,
        None,
        None,
        None,
        &ColorNorm::Linear,
        &mapper,
        &Theme::ultraplot(),
    )
    .unwrap();
    let mut b2_arrow = MeshBuilder2D::new(200.0, 200.0);
    tessellate_streamplot(
        &mut b2_arrow,
        &spec,
        &xs,
        &ys,
        &u,
        &v,
        g,
        g,
        0.5,
        Some(Color::from_hex("#2b5b84").unwrap()),
        None,
        1.0,
        100.0,
        1.0,
        None,
        None,
        None,
        None,
        &ColorNorm::Linear,
        &mapper,
        &Theme::ultraplot(),
    )
    .unwrap();
    // Check exact arrowhead count = 1 triangle (3 verts) per streamline,
    // and check the last streamline's arrowhead triangle dimensions:
    // head_len clamped to 6.5pt, head_w = 6.5 * 0.62 = 4.03pt.
    let streamlines = plotato_core::compute_streamlines(&xs, &ys, &u, &v, g, g, 0.5);
    assert!(!streamlines.is_empty());
    assert_eq!(
        b2_arrow.verts.len() - b2_base.verts.len(),
        streamlines.len() * 3,
        "expected exactly 1 arrowhead triangle (3 verts) per streamline"
    );
    assert_eq!(
        b2_arrow.indices.len() - b2_base.indices.len(),
        streamlines.len() * 3,
        "expected exactly 1 arrowhead triangle (3 indices) per streamline"
    );
    let n_verts = b2_arrow.verts.len();
    let tip = b2_arrow.verts[n_verts - 3].pos;
    let b0 = b2_arrow.verts[n_verts - 2].pos;
    let b1 = b2_arrow.verts[n_verts - 1].pos;
    let base_mid = [0.5 * (b0[0] + b1[0]), 0.5 * (b0[1] + b1[1])];
    let len = (tip[0] - base_mid[0]).hypot(tip[1] - base_mid[1]);
    let width = (b0[0] - b1[0]).hypot(b0[1] - b1[1]);
    assert!(
        (len - 6.5).abs() < 0.05,
        "expected clamped head_len=6.5, got {len}"
    );
    assert!(
        (width - 6.5 * 0.62).abs() < 0.05,
        "expected head_w=4.03, got {width}"
    );
}

#[test]
fn hatch_patterns_all_7_variants_rect_and_polygon_strict_clipping() {
    use crate::tessellate::MeshBuilder2D;
    use crate::tessellate_v3::{push_hatch_polygon, push_hatch_rect};
    use plotato_core::PatchSpec;

    let all_hatches = [
        HatchPattern::Slash,
        HatchPattern::BackSlash,
        HatchPattern::Cross,
        HatchPattern::Plus,
        HatchPattern::Horizontal,
        HatchPattern::Vertical,
        HatchPattern::Dots,
    ];

    // 1. Direct strict geometric clipping check on rect and concave polygon
    let rx = 20.0;
    let ry = 30.0;
    let rw = 60.0;
    let rh = 40.0;
    let col = [0.1, 0.1, 0.1, 1.0];
    for hatch in all_hatches {
        let mut b2 = MeshBuilder2D::new(200.0, 200.0);
        push_hatch_rect(&mut b2, rx, ry, rw, rh, hatch, col);
        assert!(
            !b2.verts.is_empty() && !b2.indices.is_empty(),
            "hatch {hatch:?} emitted no rect geometry"
        );
        for v in &b2.verts {
            assert!(
                v.pos[0] >= (rx as f32) - 0.5
                    && v.pos[0] <= (rx + rw) as f32 + 0.5
                    && v.pos[1] >= (ry as f32) - 0.5
                    && v.pos[1] <= (ry + rh) as f32 + 0.5,
                "rect hatch {hatch:?} leaked outside bounds: {:?}",
                v.pos
            );
        }
    }

    // Concave L-shaped polygon
    let poly = [
        (20.0, 20.0),
        (100.0, 20.0),
        (100.0, 50.0),
        (55.0, 50.0),
        (55.0, 100.0),
        (20.0, 100.0),
    ];
    for hatch in all_hatches {
        let mut b2 = MeshBuilder2D::new(200.0, 200.0);
        push_hatch_polygon(&mut b2, &poly, hatch, col);
        assert!(
            !b2.verts.is_empty() && !b2.indices.is_empty(),
            "hatch {hatch:?} emitted no polygon geometry"
        );
        for v in &b2.verts {
            assert!(
                v.pos[0] >= 19.4 && v.pos[0] <= 100.6 && v.pos[1] >= 19.4 && v.pos[1] <= 100.6,
                "poly hatch {hatch:?} leaked outside bbox: {:?}",
                v.pos
            );
            // Must stay out of the concave cutout [56, 100] x [51, 100]
            assert!(
                !(v.pos[0] > 56.0 && v.pos[1] > 51.0),
                "poly hatch {hatch:?} leaked into concave notch: {:?}",
                v.pos
            );
        }
    }

    // 2. End-to-end GPU render across Bar, Histogram, BoxPlot, FillBetween, and all hatched PatchSpecs
    let mut fig = FigureSpec::subplots(1, 2).with_suptitle("Hatching Suite");
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.set_title("Bars, Hist, Box");
        for (i, &h) in all_hatches.iter().enumerate() {
            ax.add_series(SeriesSpec::Bar {
                positions: vec![i as f64],
                heights: vec![2.0 + 0.3 * i as f64],
                bottoms: None,
                width: 0.7,
                horizontal: false,
                color: Color::from_hex("#DCEBF7").unwrap(),
                edgecolor: Some(Color::from_hex("#22252A").unwrap()),
                edgewidth: 0.6,
                alpha: 1.0,
                label: None,
                category_labels: None,
                hatch: h,
                zorder: 1,
            });
        }
        ax.add_series(SeriesSpec::Histogram {
            values: vec![0.1, 0.3, 0.5, 0.7, 0.9, 1.2, 1.5, 1.8, 2.0],
            bins: 4,
            range: Some((0.0, 2.5)),
            density: false,
            cumulative: false,
            horizontal: false,
            color: Color::from_hex("#FDE6D8").unwrap(),
            edgecolor: Some(Color::from_hex("#c85a32").unwrap()),
            alpha: 0.7,
            label: None,
            hatch: HatchPattern::Slash,
            zorder: 2,
        });
        ax.add_series(SeriesSpec::BoxPlot {
            groups: vec![BoxGroupData {
                label: Some("B".into()),
                values: vec![0.4, 0.8, 1.1, 1.4, 1.9, 2.3],
            }],
            positions: vec![7.5],
            width: 0.7,
            horizontal: false,
            show_fliers: false,
            show_means: false,
            color: Color::from_hex("#E0F2F1").unwrap(),
            edgecolor: Color::from_hex("#2a7b76").unwrap(),
            alpha: 0.85,
            label: None,
            hatch: HatchPattern::Cross,
            zorder: 3,
        });
    }
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.set_title("FillBetween & Patches");
        ax.add_series(SeriesSpec::FillBetween {
            x: vec![0.0, 1.0, 2.0, 3.0],
            y1: vec![0.2, 0.5, 0.4, 0.8],
            y2: vec![1.2, 1.7, 1.5, 1.9],
            color: Color::from_hex("#DCEBF7").unwrap(),
            alpha: 0.8,
            edgecolor: Some(Color::from_hex("#2b5b84").unwrap()),
            edgewidth: 0.7,
            label: None,
            hatch: HatchPattern::BackSlash,
            zorder: 1,
        });
        ax.add_patch(PatchSpec::HSpan {
            ymin: 2.1,
            ymax: 2.6,
            xmin_frac: 0.05,
            xmax_frac: 0.45,
            color: Color::from_hex("#FFF3CD").unwrap(),
            alpha: 0.85,
            edgecolor: Some(Color::from_hex("#22252A").unwrap()),
            label: None,
            hatch: HatchPattern::Horizontal,
            linewidth: None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::VSpan {
            xmin: 2.2,
            xmax: 2.8,
            ymin_frac: 0.55,
            ymax_frac: 0.95,
            color: Color::from_hex("#E2D9F3").unwrap(),
            alpha: 0.85,
            edgecolor: Some(Color::from_hex("#7e5a82").unwrap()),
            label: None,
            hatch: HatchPattern::Vertical,
            linewidth: None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Rect {
            x: 0.2,
            y: 2.7,
            width: 1.0,
            height: 0.9,
            facecolor: Color::WHITE,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 1.0,
            hatch: HatchPattern::Plus,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Circle {
            cx: 1.7,
            cy: 3.1,
            radius: 0.4,
            facecolor: Color::WHITE,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 1.0,
            hatch: HatchPattern::Dots,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Polygon {
            points: vec![[3.1, 2.0], [3.9, 2.2], [3.7, 3.2], [3.0, 2.9]],
            facecolor: Color::WHITE,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 1.0,
            hatch: HatchPattern::Slash,
            zorder: None,
            exclude_from_bounds: false,
        });
    }

    let img = render_rgba(&fig, 110.0).unwrap();
    assert!(count_non_bg_pixels(&img, [255, 255, 255, 255]) > 2500);
}

#[test]
fn barbs_tricolor_and_tricontour_render() {
    let mut fig = FigureSpec::subplots(1, 3).with_suptitle("Barbs, TriColor, TriContour");

    // 0: Wind Barbs covering calm (< 2.5), half (5), full (10), pennant (50)
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.set_title("Wind Barbs");
        ax.add_series(SeriesSpec::Barbs {
            x: vec![0.0, 1.0, 2.0, 3.0, 4.0],
            y: vec![0.0, 1.0, 2.0, 3.0, 4.0],
            u: vec![1.0, 5.0, 10.0, 25.0, -35.0],
            v: vec![0.5, 0.0, 10.0, 15.0, 45.0],
            color: Color::from_hex("#22252A").unwrap(),
            length_pt: 16.0,
            linewidth: 0.9,
            alpha: 1.0,
            label: Some("Wind".into()),
            zorder: 1,
            increments: None,
            flip_barb: None,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
        });
    }

    // 1: TriColor with auto-Delaunay and optional wireframe edges
    let x = vec![0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0];
    let y = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0];
    let z = vec![0.0, 0.5, 1.0, 0.5, 1.5, 0.8, 1.0, 0.8, 0.2];
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.set_title("TriColor");
        ax.add_series(SeriesSpec::TriColor {
            x: x.clone(),
            y: y.clone(),
            z: z.clone(),
            triangles: None,
            colormap: "Viridis".into(),
            vmin: None,
            vmax: None,
            edgecolor: Some(Color::from_hex("#22252A").unwrap()),
            edgewidth: 0.5,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
    }

    // 2: TriContour filled bands + overlaid contour lines
    {
        let ax = fig.axes_mut(2).unwrap();
        ax.set_title("TriContour");
        ax.add_series(SeriesSpec::TriContour {
            x: x.clone(),
            y: y.clone(),
            z: z.clone(),
            triangles: None,
            levels: vec![0.2, 0.5, 0.8, 1.1, 1.4],
            filled: true,
            colormap: "Fire".into(),
            vmin: None,
            vmax: None,
            linewidth: 0.8,
            alpha: 0.9,
            label: None,
            zorder: 1,
        });
        ax.add_series(SeriesSpec::TriContour {
            x,
            y,
            z,
            triangles: None,
            levels: vec![0.5, 0.8, 1.1],
            filled: false,
            colormap: "Greys".into(),
            vmin: Some(0.0),
            vmax: Some(1.5),
            linewidth: 1.0,
            alpha: 1.0,
            label: None,
            zorder: 2,
        });
    }

    let layout = solve_layout(&fig).unwrap();
    for opts in [RenderOptions::fast(110.0), RenderOptions::quality(110.0)] {
        let img = render_rgba_with_options(&fig, &opts).unwrap();
        for al in &layout.axes {
            let pb = al.plot_box;
            let x0 = pt_to_px(pb.x, 110.0).floor() as u32;
            let y0 = pt_to_px(pb.y, 110.0).floor() as u32;
            let x1 = (pt_to_px(pb.right(), 110.0).ceil() as u32).min(img.width);
            let y1 = (pt_to_px(pb.bottom(), 110.0).ceil() as u32).min(img.height);
            let mut non_white = 0usize;
            for py in y0..y1 {
                for px in x0..x1 {
                    let idx = ((py * img.width + px) * 4) as usize;
                    if img.pixels[idx] < 245
                        || img.pixels[idx + 1] < 245
                        || img.pixels[idx + 2] < 245
                    {
                        non_white += 1;
                    }
                }
            }
            assert!(
                non_white > 150,
                "subplot {} should render visible pixels (non_white={non_white})",
                al.axes_id
            );
        }
    }
}

#[test]
fn insets_and_secondary_axes_all_four_sides_render() {
    use plotato_core::{AxesSpec, GridCell};

    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(
        0,
        vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        vec![0.1, 0.9, 2.4, 2.6, 1.2, 0.4],
        Some("Host"),
    )
    .unwrap();

    let mut inset_ax = AxesSpec::new(
        100,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    );
    inset_ax.add_line(
        vec![1.8, 2.0, 2.5, 3.0, 3.2],
        vec![2.1, 2.4, 2.7, 2.6, 2.3],
        None,
        &Theme::ultraplot(),
    );
    inset_ax.config.xlim = Some((1.8, 3.2));
    inset_ax.config.ylim = Some((2.0, 2.8));
    inset_ax.config.facecolor = Some(Color::from_hex("#F8FAFC").unwrap());

    let ax = fig.axes_mut(0).unwrap();
    ax.set_xlabel("Primary X").set_ylabel("Primary Y");
    ax.insets.push(InsetSpec {
        bounds_frac: [0.55, 0.52, 0.40, 0.42],
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: true,
        indicator_color: Color::from_hex("#c85a32").unwrap(),
        indicator_linewidth: None,
        indicator_facecolor: None,
        indicator_dashed: false,
        axes: Box::new(inset_ax),
    });

    for (side, lbl) in [
        (Side::Top, "Sec Top"),
        (Side::Right, "Sec Right"),
        (Side::Bottom, "Sec Bottom"),
        (Side::Left, "Sec Left"),
    ] {
        ax.config.secondary_axes.push(SecondaryAxisSpec {
            side,
            tick_values: vec![0.5, 1.5, 2.5],
            tick_labels: vec!["A".into(), "B".into(), "C".into()],
            label: Some(lbl.into()),
        });
    }

    let layout = solve_layout(&fig).unwrap();
    assert_eq!(layout.axes[0].insets.len(), 1);
    assert!(layout.axes[0].insets[0].indicator_rect.is_some());
    assert_eq!(layout.axes[0].insets[0].connectors.len(), 2);
    assert_eq!(layout.axes[0].secondary_axes.len(), 4);

    let cache = SceneCache::build(&fig, &layout).unwrap();
    // Secondary axis labels + ticks must produce TextLabels on all 4 sides
    for expected in [
        "Sec Top",
        "Sec Right",
        "Sec Bottom",
        "Sec Left",
        "A",
        "B",
        "C",
    ] {
        assert!(
            cache.labels.iter().any(|l| l.text == expected),
            "missing secondary axis label `{expected}` in SceneCache::labels"
        );
    }

    let img = cache.render_rgba(120.0).unwrap();
    assert!(count_non_bg_pixels(&img, [255, 255, 255, 255]) > 1500);
}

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
        x: vec![0.0, 0.785, 1.57, 2.356, 3.14],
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

#[test]
fn visual_parity_fixes_inset_spines_abc_geo_polar_contourf() {
    use plotato_core::{AxesSpec, GeoProjection, GridCell, PolarConfig};

    // 1. Inset zoom indicator facecolor, linewidth, solid vs dashed connectors
    let mut inset_fig = FigureSpec::subplots(1, 1);
    inset_fig
        .add_line(0, vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 1.0, 4.0, 9.0], None)
        .unwrap();
    let mut sub_ax = AxesSpec::new(
        100,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    );
    sub_ax.config.xlim = Some((0.5, 1.5));
    sub_ax.config.ylim = Some((0.5, 2.5));
    sub_ax.add_line(
        vec![0.5, 1.0, 1.5],
        vec![0.25, 1.0, 2.25],
        None,
        &Theme::ultraplot(),
    );
    inset_fig.axes[0].insets.push(InsetSpec {
        bounds_frac: [0.55, 0.55, 0.35, 0.35],
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: true,
        indicator_color: Color::from_hex("#dc2626").unwrap(),
        indicator_linewidth: Some(1.6),
        indicator_facecolor: Some(Color::rgba(0.95, 0.80, 0.80, 0.35)),
        indicator_dashed: false,
        axes: Box::new(sub_ax),
    });
    let inset_layout = solve_layout(&inset_fig).unwrap();
    let inset_scene = SceneCache::build(&inset_fig, &inset_layout).unwrap();
    assert!(
        inset_scene
            .vertices_2d
            .iter()
            .any(|v| { (v.color[0] - 0.95).abs() < 0.02 && (v.color[3] - 0.35).abs() < 0.02 })
    );

    // 2. Cartesian uniform 4-spine color= + inner abc white halo
    let mut cart_fig = FigureSpec::subplots(1, 1).with_abc(AbcConfig {
        style: "a".to_string(),
        loc: AbcLocation::UpperLeftInner,
    });
    cart_fig
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    let red = Color::from_hex("#dc2626").unwrap();
    cart_fig.axes[0].config.x_color = Some(red);
    cart_fig.axes[0].config.y_color = Some(red);
    let cart_layout = solve_layout(&cart_fig).unwrap();
    let cart_scene = SceneCache::build(&cart_fig, &cart_layout).unwrap();
    let abc_lbl = cart_scene
        .labels
        .iter()
        .find(|l| l.text == "a")
        .expect("inner abc label must exist");
    assert_eq!(abc_lbl.border_color, Some(Color::WHITE));
    assert!((abc_lbl.border_width_pt - 2.0).abs() < 1e-6);
    // Top and right spines should carry the red accent color too
    let pb = cart_layout.axes[0].plot_box;
    let has_red_top_spine = cart_scene.vertices_2d.iter().any(|v| {
        (v.color[0] - red.r).abs() < 0.02
            && (v.color[1] - red.g).abs() < 0.02
            && (v.color[2] - red.b).abs() < 0.02
            && (v.pos[1] as f64 - pb.y).abs() < 1.5
    });
    assert!(
        has_red_top_spine,
        "uniform x_color==y_color must color top spine"
    );

    // 3. Geo border & degree tick labels honor x_color / y_color
    let mut geo_fig = FigureSpec::subplots(1, 1);
    let blue = Color::from_hex("#1d4ed8").unwrap();
    let green = Color::from_hex("#15803d").unwrap();
    geo_fig.axes[0].config.x_color = Some(blue);
    geo_fig.axes[0].config.y_color = Some(green);
    geo_fig.axes[0].projection = AxesProjection::Geo {
        projection: GeoProjection::PlateCarree,
        show_coastlines: false,
        show_graticules: true,
        ocean_color: None,
        land_color: None,
        show_borders: false,
        show_rivers: false,
        center_lon: 0.0,
        lonlim: Some((-20.0, 40.0)),
        latlim: Some((20.0, 60.0)),
        boundinglat: None,
        lon_step: Some(20.0),
        lat_step: Some(20.0),
        show_labels: true,
        show_lon_labels: Some(true),
        show_lat_labels: Some(true),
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
    let geo_layout = solve_layout(&geo_fig).unwrap();
    let geo_scene = SceneCache::build(&geo_fig, &geo_layout).unwrap();
    let lon_lbl = geo_scene
        .labels
        .iter()
        .find(|l| l.text.contains('E') || l.text.contains('W'))
        .expect("geo lon tick label");
    let lat_lbl = geo_scene
        .labels
        .iter()
        .find(|l| l.text.contains('N') || l.text.contains('S'))
        .expect("geo lat tick label");
    assert_eq!(lon_lbl.color, blue);
    assert_eq!(lat_lbl.color, green);

    // 4. Polar annular hole (r0 < r_min), accent color, and small-radius label thinning
    let mut polar_fig = FigureSpec::subplots(1, 1).with_size_in(1.8, 1.8);
    polar_fig.axes[0].projection = AxesProjection::Polar;
    polar_fig.axes[0].config.x_color = Some(red);
    polar_fig.axes[0].config.y_color = Some(red);
    polar_fig.axes[0].config.ylim = Some((0.5, 1.0));
    polar_fig.axes[0].config.yticks = Some(vec![0.5, 0.6, 0.7, 0.8, 0.9, 1.0]);
    polar_fig.axes[0].config.polar = PolarConfig {
        theta0_deg: 0.0,
        theta_dir: 1.0,
        thetalim: Some((0.0, 180.0)),
        r0: Some(0.0),
        r_label_pos_deg: 22.5,
        show_r_border: true,
        r_scale_log: false,
        theta_step_deg: Some(45.0),
        theta_label: None,
        r_label: None,
    };
    let polar_layout = solve_layout(&polar_fig).unwrap();
    let pm = crate::tessellate_v2::PolarMapper::from_axes(
        polar_layout.axes[0].plot_box,
        polar_layout.axes[0].y_bounds,
        &polar_fig.axes[0],
    );
    assert!(
        pm.outer_r < 55.0,
        "expected small polar radius, got {}",
        pm.outer_r
    );
    assert!(
        (pm.inner_r - 0.5 * pm.outer_r).abs() < 1e-6,
        "expected inner_r == 0.5 * outer_r for r0=0, rlim=(0.5, 1.0)"
    );
    let polar_scene = SceneCache::build(&polar_fig, &polar_layout).unwrap();
    assert!(polar_scene.labels.iter().all(|l| l.color == red));
    let radial_labels: Vec<&crate::text::TextLabel> = polar_scene
        .labels
        .iter()
        .filter(|l| !l.text.ends_with('°'))
        .collect();
    assert!(
        radial_labels.iter().any(|l| l.text == "0.5"),
        "annular radial labels must start at r_min: {:?}",
        radial_labels.iter().map(|l| &l.text).collect::<Vec<_>>()
    );
    assert!(
        radial_labels.len() < 6,
        "small-radius polar subplot must thin colliding radial labels, got {}",
        radial_labels.len()
    );

    // 5. contourf out-of-range band fill clamping (no white holes outside levels)
    let mut cf_fig = FigureSpec::subplots(1, 1);
    let xs = vec![0.0, 1.0, 2.0];
    let ys = vec![0.0, 1.0, 2.0];
    // All z values are either strictly below levels[0]=0.0 or strictly above levels[last]=3.0
    let zs = vec![-2.0, -1.5, 5.0, -1.0, 4.5, 6.0, 4.0, 5.5, 7.0];
    cf_fig.axes[0].add_series(SeriesSpec::Contour {
        x: xs,
        y: ys,
        z: zs,
        nrows: 3,
        ncols: 3,
        levels: vec![0.0, 1.0, 2.0, 3.0],
        filled: true,
        extend: plotato_core::ColorbarExtend::Both,
        colormap: "viridis".into(),
        vmin: Some(0.0),
        vmax: Some(3.0),
        linewidth: 0.8,
        linestyles: None,
        alpha: 1.0,
        label: None,
        zorder: 1,
    });
    let cf_layout = solve_layout(&cf_fig).unwrap();
    let cf_scene = SceneCache::build(&cf_fig, &cf_layout).unwrap();
    assert!(
        cf_scene
            .vertices_2d
            .iter()
            .all(|v| v.pos[0].is_finite() && v.pos[1].is_finite()),
        "contourf out-of-range bands must never emit NaN/Inf vertices"
    );
    let cf_img = render_rgba_with_layout(&cf_fig, &cf_layout, 72.0).unwrap();
    // Check a pixel inside the plot area is non-white (filled by under/over bands)
    assert!(count_non_bg_pixels(&cf_img, [255, 255, 255, 255]) > 500);
}

#[test]
fn alignment_wave1_renderer_fixes_wgpu() {
    use plotato_core::{
        AnnotationSpec, AxesProjection, ColorNorm, ColorbarExtend, GeoProjection, GuideAlign,
        GuideSpec, GuideTarget, Interpolation, SeriesSpec, Side,
    };
    use plotato_style::{Color, TextAlign};

    // 1 & 2. Uneven discrete colorbar (equal visual bands + ticks at exact bin boundaries),
    // reversed levels (vmin > vmax), draw_edges=false vs true, extend='both', and right-side label clipping guard
    let mut cb_fig = FigureSpec::subplots(1, 2);
    let uneven = vec![0.0, 1.0, 2.0, 5.0, 10.0, 50.0];
    cb_fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Axes(0),
        side: Side::Right,
        colormap: "Viridis".into(),
        vmin: 0.0,
        vmax: 50.0,
        label: Some("Uneven".into()),
        ticks: Some(uneven.clone()),
        width_pt: None,
        pad_pt: None,
        extend: ColorbarExtend::Both,
        inset: None,
        norm: Some(ColorNorm::Boundary(uneven.clone())),
        length_frac: None,
        draw_edges: false,
        reverse: false,
        tick_loc: None,
        locator: None,
        formatter: None,
        align: GuideAlign::Center,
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
    cb_fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Figure,
        side: Side::Bottom,
        colormap: "Plasma".into(),
        vmin: 50.0,
        vmax: 0.0,
        label: Some("My Label".into()),
        ticks: Some(vec![50.0, 10.0, 5.0, 2.0, 1.0, 0.0]),
        width_pt: None,
        pad_pt: None,
        extend: ColorbarExtend::Both,
        inset: None,
        norm: Some(ColorNorm::Boundary(vec![50.0, 10.0, 5.0, 2.0, 1.0, 0.0])),
        length_frac: None,
        draw_edges: false,
        reverse: false,
        tick_loc: None,
        locator: None,
        formatter: None,
        align: GuideAlign::Center,
        tick_len_pt: None,
        tick_dir: None,
        minor_ticks: false,
        label_loc: Some(Side::Right),
        label_weight: None,
        label_rotation: None,
        extend_size_pt: None,
        extend_rect: false,
        label_size: None,
        tick_label_size: None,
        id: None,
    });
    let cb_layout = solve_layout(&cb_fig).unwrap();
    let cb_scene = SceneCache::build(&cb_fig, &cb_layout).unwrap();

    // Check vertical uneven colorbar tick labels ("0", "1", "2", "5", "10", "50") are equally spaced in y!
    let tick_y = |txt: &str| -> f64 {
        cb_scene
            .labels
            .iter()
            .find(|l| l.text == txt && l.align == TextAlign::Left)
            .unwrap_or_else(|| panic!("missing right-side colorbar tick {txt:?}"))
            .y_pt
    };
    let ys = [
        tick_y("0"),
        tick_y("1"),
        tick_y("2"),
        tick_y("5"),
        tick_y("10"),
        tick_y("50"),
    ];
    let step0 = (ys[0] - ys[1]).abs();
    for w in ys.windows(2) {
        let d = (w[0] - w[1]).abs();
        assert!(
            (d - step0).abs() < 0.5,
            "discrete uneven colorbar ticks must be equally spaced at bin boundaries: {ys:?}"
        );
    }

    // Reversed bottom colorbar ticks ("0", "50") must be ascending left-to-right!
    let x0 = cb_scene
        .labels
        .iter()
        .find(|l| {
            l.text == "0"
                && l.align == TextAlign::Center
                && l.y_pt > cb_layout.colorbars[1].bar_rect.y
        })
        .expect("reversed cb tick 0")
        .x_pt;
    let x50 = cb_scene
        .labels
        .iter()
        .find(|l| {
            l.text == "50"
                && l.align == TextAlign::Center
                && l.y_pt > cb_layout.colorbars[1].bar_rect.y
        })
        .expect("reversed cb tick 50")
        .x_pt;
    assert!(
        x0 < x50,
        "reversed levels colorbar ticks must be ascending left-to-right (x0={x0}, x50={x50})"
    );

    // Right-side label ("My Label") must stay cleanly inside canvas width
    let my_lbl = cb_scene
        .labels
        .iter()
        .find(|l| l.text == "My Label")
        .expect("My Label must exist");
    assert!(
        my_lbl.x_pt < cb_layout.figure_width_pt - 2.0,
        "My Label x={} must stay inside canvas width {}",
        my_lbl.x_pt,
        cb_layout.figure_width_pt
    );

    // draw_edges=false emits fewer vertices than draw_edges=true
    let mut de_false = FigureSpec::subplots(1, 1);
    let mut de_true = FigureSpec::subplots(1, 1);
    for (f, de) in [(&mut de_false, false), (&mut de_true, true)] {
        f.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Axes(0),
            side: Side::Right,
            colormap: "Viridis".into(),
            vmin: 0.0,
            vmax: 10.0,
            label: None,
            ticks: None,
            width_pt: None,
            pad_pt: None,
            extend: ColorbarExtend::Neither,
            inset: None,
            norm: Some(ColorNorm::Boundary(vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0])),
            length_frac: None,
            draw_edges: de,
            reverse: false,
            tick_loc: None,
            locator: None,
            formatter: None,
            align: GuideAlign::Center,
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
    }
    let s_no_edges = SceneCache::build(&de_false, &solve_layout(&de_false).unwrap()).unwrap();
    let s_with_edges = SceneCache::build(&de_true, &solve_layout(&de_true).unwrap()).unwrap();
    assert!(
        s_with_edges.indices_2d.len() > s_no_edges.indices_2d.len(),
        "draw_edges=true must add divider geometry while draw_edges=false omits it"
    );

    // 3. Inner title z-order & crisp white halo/bbox rendered AFTER annotations
    let mut title_fig = FigureSpec::subplots(1, 1);
    title_fig.axes[0].config.uctitle = Some("INNER_TITLE".into());
    title_fig.axes[0].config.title_bbox = true;
    title_fig.axes[0].annotations.push(AnnotationSpec {
        text: "UNDER_ANN".into(),
        x: 0.5,
        y: 0.9,
        in_axes_fraction: true,
        color: Some(Color::from_hex("#0000ff").unwrap()),
        font_size: Some(12.0),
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
    });
    let title_layout = solve_layout(&title_fig).unwrap();
    let title_scene = SceneCache::build(&title_fig, &title_layout).unwrap();
    let ann_idx = title_scene
        .labels
        .iter()
        .position(|l| l.text == "UNDER_ANN")
        .expect("annotation label");
    let title_idx = title_scene
        .labels
        .iter()
        .position(|l| l.text == "INNER_TITLE")
        .expect("inner title label");
    assert!(
        title_idx > ann_idx,
        "inner title must be rasterized AFTER annotations"
    );
    assert!(
        title_scene.labels[title_idx].bbox.is_some(),
        "inner title with title_bbox=true must carry TextBbox for top-layer rasterization"
    );
    // Rasterize to verify TextBbox rasterization runs cleanly without error
    let title_img = render_rgba_with_layout(&title_fig, &title_layout, 72.0).unwrap();
    assert!(count_non_bg_pixels(&title_img, [255, 255, 255, 255]) > 100);

    // 4. GeoAxes default black land, white ocean, and land ABOVE Image series
    let mut geo_fig = FigureSpec::subplots(1, 1);
    geo_fig.axes[0].projection = AxesProjection::Geo {
        projection: GeoProjection::PlateCarree,
        show_coastlines: true,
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
    geo_fig.axes[0].add_series(SeriesSpec::Image {
        data: vec![0.5, 0.5, 0.5, 0.5],
        nrows: 2,
        ncols: 2,
        extent: Some([-120.0, 120.0, -45.0, 45.0]),
        colormap: "Viridis".into(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        origin_lower: true,
        interpolation: Interpolation::Nearest,
        alpha: 1.0,
        label: None,
        zorder: 1,
    });
    let geo_layout = solve_layout(&geo_fig).unwrap();
    let geo_scene = SceneCache::build(&geo_fig, &geo_layout).unwrap();
    let viridis_mid = geo_fig.resolve_colormap("Viridis").unwrap().sample(0.5);
    let first_img_v = geo_scene
        .vertices_2d
        .iter()
        .position(|v| {
            (v.color[0] - viridis_mid.r).abs() < 0.03
                && (v.color[1] - viridis_mid.g).abs() < 0.03
                && (v.color[2] - viridis_mid.b).abs() < 0.03
        })
        .expect("geo image vertices must exist");
    let last_black_land_v = geo_scene
        .vertices_2d
        .iter()
        .rposition(|v| {
            v.color[0] < 0.01 && v.color[1] < 0.01 && v.color[2] < 0.01 && v.color[3] > 0.99
        })
        .expect("default black geo land vertices must exist");
    assert!(
        last_black_land_v > first_img_v,
        "black geo land polygons must be tessellated AFTER/ABOVE gridded Image series"
    );

    // 5. Tick width=0 disables ticks & huge tickwidth=45pt is clamped cleanly
    let mut tw_fig = FigureSpec::subplots(1, 2);
    tw_fig.axes[0].config.xtick_width_pt = Some(0.0);
    tw_fig.axes[0].config.ytick_width_pt = Some(0.0);
    tw_fig.axes[1].config.xtick_width_pt = Some(45.0);
    tw_fig.axes[1].config.ytick_width_pt = Some(45.0);
    let tw_layout = solve_layout(&tw_fig).unwrap();
    let tw_img = render_rgba_with_layout(&tw_fig, &tw_layout, 72.0).unwrap();
    // Ensure subplot 1 is NOT covered by a giant black slab (non-white pixels remain a modest fraction)
    let total_px = (tw_img.width * tw_img.height) as usize;
    let dark_px = tw_img
        .pixels
        .chunks_exact(4)
        .filter(|px| px[0] < 30 && px[1] < 30 && px[2] < 30)
        .count();
    assert!(
        dark_px < total_px / 6,
        "clamped tickwidth must not cover subplot with giant black bars (dark_px={dark_px}, total={total_px})"
    );
}

#[test]
fn contourf_extend_modes_cartesian_and_geo_wgpu() {
    use plotato_core::{AxesProjection, ColorbarExtend, GeoProjection, SeriesSpec};

    let has_color = |scene: &SceneCache, target: plotato_style::Color| -> bool {
        scene.vertices_2d.iter().any(|v| {
            (v.color[0] - target.r).abs() < 0.015
                && (v.color[1] - target.g).abs() < 0.015
                && (v.color[2] - target.b).abs() < 0.015
                && v.color[3] > 0.9
        })
    };

    let mixed_z: Vec<f64> = (0..16).map(|i| -1.0 + i as f64 * (3.0 / 15.0)).collect();
    let levels = vec![0.25, 0.5, 0.75];

    for geo in [false, true] {
        let tag = if geo { "geo" } else { "cartesian" };
        for extend in [
            ColorbarExtend::Neither,
            ColorbarExtend::Min,
            ColorbarExtend::Max,
            ColorbarExtend::Both,
        ] {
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
                z: mixed_z.clone(),
                nrows: 4,
                ncols: 4,
                levels: levels.clone(),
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
            let cmap = fig.resolve_colormap("Viridis").unwrap();
            let layout = solve_layout(&fig).unwrap();
            let scene = SceneCache::build(&fig, &layout).unwrap();

            assert!(
                has_color(&scene, cmap.sample(0.25)) && has_color(&scene, cmap.sample(0.75)),
                "{tag} ({extend:?}): inner contour bands must be tessellated"
            );
            let expect_under = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
            let expect_over = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
            assert_eq!(
                has_color(&scene, cmap.sample(0.0)),
                expect_under,
                "{tag} ({extend:?}): under-range band mismatch"
            );
            assert_eq!(
                has_color(&scene, cmap.sample(1.0)),
                expect_over,
                "{tag} ({extend:?}): over-range band mismatch"
            );
        }
    }
}

#[test]
fn geo_series_parity_barbs_streamplot_fillbetween_tricontour_tricolor_hexbin_wgpu() {
    use plotato_core::{AxesProjection, ColorNorm, GeoProjection, SeriesSpec};

    let make_geo_fig = |projection: GeoProjection, show_coastlines: bool| {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = AxesProjection::Geo {
            projection,
            show_coastlines,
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
        fig
    };

    let base_fig = make_geo_fig(GeoProjection::PlateCarree, false);
    let base_scene = SceneCache::build(&base_fig, &solve_layout(&base_fig).unwrap()).unwrap();
    let base_idx_count = base_scene.indices_2d.len();

    // 1. Barbs (calm, standard, 50-kt pennant, extreme capped <= 200 guard, NaN)
    let mut barbs_fig = make_geo_fig(GeoProjection::PlateCarree, false);
    barbs_fig.axes[0].add_series(SeriesSpec::Barbs {
        x: vec![-120.0, -60.0, 0.0, 60.0, 120.0, 150.0],
        y: vec![-30.0, 0.0, 25.0, 45.0, -15.0, 10.0],
        u: vec![0.0, 15.0, 55.0, 1e9, f64::NAN, -25.0],
        v: vec![0.0, 10.0, 35.0, 1e9, 10.0, 40.0],
        color: Color::from_hex("#1d4ed8").unwrap(),
        length_pt: 16.0,
        linewidth: 1.0,
        alpha: 1.0,
        label: None,
        zorder: 2,
        increments: None,
        flip_barb: None,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
    });
    let barbs_scene = SceneCache::build(&barbs_fig, &solve_layout(&barbs_fig).unwrap()).unwrap();
    assert!(
        barbs_scene.indices_2d.len() > base_idx_count,
        "Geo Barbs must emit non-empty geometry"
    );
    let barbs_img = render_rgba(&barbs_fig, 72.0).unwrap();
    assert!(count_non_bg_pixels(&barbs_img, [255, 255, 255, 255]) > 100);

    // 2. StreamPlot (solid color on PlateCarree + colormap on Orthographic)
    let sx: Vec<f64> = vec![-120.0, -60.0, 0.0, 60.0, 120.0];
    let sy: Vec<f64> = vec![-60.0, -30.0, 0.0, 30.0, 60.0];
    let mut su = Vec::with_capacity(25);
    let mut sv = Vec::with_capacity(25);
    for &lat in &sy {
        for &lon in &sx {
            su.push(10.0 + 0.05 * lat);
            sv.push(-5.0 * (lon.to_radians()).sin());
        }
    }
    let mut stream_fig = make_geo_fig(GeoProjection::PlateCarree, false);
    stream_fig.axes[0].add_series(SeriesSpec::StreamPlot {
        x: sx.clone(),
        y: sy.clone(),
        u: su.clone(),
        v: sv.clone(),
        nrows: 5,
        ncols: 5,
        density: 1.0,
        color: None,
        colormap: Some("Viridis".into()),
        linewidth: 1.1,
        arrow_size: 5.0,
        alpha: 0.9,
        label: None,
        zorder: 2,
        vmin: None,
        vmax: None,
        linewidth_range: None,
        linewidth_field: None,
    });
    let stream_scene = SceneCache::build(&stream_fig, &solve_layout(&stream_fig).unwrap()).unwrap();
    assert!(
        stream_scene.indices_2d.len() > base_idx_count,
        "Geo StreamPlot (colormap) must emit non-empty geometry"
    );
    let mut stream_ortho = make_geo_fig(
        GeoProjection::Orthographic {
            center_lon: 0.0,
            center_lat: 20.0,
        },
        false,
    );
    stream_ortho.axes[0].add_series(SeriesSpec::StreamPlot {
        x: sx,
        y: sy,
        u: su,
        v: sv,
        nrows: 5,
        ncols: 5,
        density: 1.0,
        color: Some(Color::from_hex("#0f766e").unwrap()),
        colormap: None,
        linewidth: 1.0,
        arrow_size: 4.5,
        alpha: 1.0,
        label: None,
        zorder: 2,
        vmin: None,
        vmax: None,
        linewidth_range: None,
        linewidth_field: None,
    });
    let stream_ortho_img = render_rgba(&stream_ortho, 72.0).unwrap();
    assert!(count_non_bg_pixels(&stream_ortho_img, [255, 255, 255, 255]) > 100);

    // 3. FillBetween (with dateline jump + alpha + edge)
    let mut fb_fig = make_geo_fig(GeoProjection::PlateCarree, false);
    fb_fig.axes[0].add_series(SeriesSpec::FillBetween {
        x: vec![-120.0, -60.0, 0.0, 170.0, -170.0, -150.0],
        y1: vec![-15.0, -10.0, -12.0, -10.0, -10.0, -12.0],
        y2: vec![15.0, 20.0, 18.0, 15.0, 15.0, 18.0],
        color: Color::from_hex("#2563eb").unwrap(),
        alpha: 0.4,
        edgecolor: Some(Color::from_hex("#1e3a8a").unwrap()),
        edgewidth: 0.8,
        label: None,
        hatch: HatchPattern::None,
        zorder: 1,
    });
    let fb_scene = SceneCache::build(&fb_fig, &solve_layout(&fb_fig).unwrap()).unwrap();
    assert!(
        fb_scene.indices_2d.len() > base_idx_count,
        "Geo FillBetween must emit non-empty geometry"
    );

    // 4. TriContour (filled + unfilled, Delaunay fallback + dateline-wrap skip)
    let tri_lon = vec![-100.0, -40.0, 20.0, 80.0, -70.0, -10.0, 50.0, -40.0, 20.0];
    let tri_lat = vec![-40.0, -40.0, -40.0, -40.0, 10.0, 10.0, 10.0, 50.0, 50.0];
    let tri_z = vec![0.1, 0.3, 0.5, 0.2, 0.6, 0.9, 0.7, 0.4, 0.8];

    let mut tc_fill_fig = make_geo_fig(GeoProjection::PlateCarree, true);
    tc_fill_fig.axes[0].add_series(SeriesSpec::TriContour {
        x: tri_lon.clone(),
        y: tri_lat.clone(),
        z: tri_z.clone(),
        triangles: None,
        levels: vec![0.2, 0.4, 0.6, 0.8],
        filled: true,
        colormap: "Viridis".into(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        linewidth: 0.8,
        alpha: 0.9,
        label: None,
        zorder: 1,
    });
    let tc_fill_scene =
        SceneCache::build(&tc_fill_fig, &solve_layout(&tc_fill_fig).unwrap()).unwrap();
    let viridis_mid = tc_fill_fig.resolve_colormap("Viridis").unwrap().sample(0.5);
    let first_tc_v = tc_fill_scene
        .vertices_2d
        .iter()
        .position(|v| {
            (v.color[0] - viridis_mid.r).abs() < 0.05
                && (v.color[1] - viridis_mid.g).abs() < 0.05
                && (v.color[2] - viridis_mid.b).abs() < 0.05
        })
        .expect("filled Geo TriContour vertices must exist");
    let last_land_v = tc_fill_scene
        .vertices_2d
        .iter()
        .rposition(|v| {
            v.color[0] < 0.01 && v.color[1] < 0.01 && v.color[2] < 0.01 && v.color[3] > 0.99
        })
        .expect("default black geo land vertices must exist");
    assert!(
        last_land_v > first_tc_v,
        "filled Geo TriContour must draw beneath land polygons"
    );

    let mut tc_line_fig = make_geo_fig(GeoProjection::PlateCarree, false);
    tc_line_fig.axes[0].add_series(SeriesSpec::TriContour {
        x: tri_lon.clone(),
        y: tri_lat.clone(),
        z: tri_z.clone(),
        triangles: None,
        levels: vec![0.3, 0.5, 0.7],
        filled: false,
        colormap: "Plasma".into(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        linewidth: 1.0,
        alpha: 1.0,
        label: None,
        zorder: 2,
    });
    let tc_line_scene =
        SceneCache::build(&tc_line_fig, &solve_layout(&tc_line_fig).unwrap()).unwrap();
    assert!(
        tc_line_scene.indices_2d.len() > base_idx_count,
        "unfilled Geo TriContour must emit non-empty geometry"
    );

    // 5. TriColor (drawn beneath land polygons + dateline-wrap skip)
    let mut tricolor_fig = make_geo_fig(GeoProjection::PlateCarree, true);
    tricolor_fig.axes[0].add_series(SeriesSpec::TriColor {
        x: tri_lon,
        y: tri_lat,
        z: tri_z,
        triangles: None,
        colormap: "Fire".into(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        edgecolor: Some(Color::WHITE),
        edgewidth: 0.4,
        alpha: 0.95,
        label: None,
        zorder: 1,
    });
    let tricolor_scene =
        SceneCache::build(&tricolor_fig, &solve_layout(&tricolor_fig).unwrap()).unwrap();
    let tricolor_first_non_bw = tricolor_scene
        .vertices_2d
        .iter()
        .position(|v| (v.color[0] - v.color[2]).abs() > 0.15)
        .expect("Geo TriColor colored vertices must exist");
    let tricolor_last_land = tricolor_scene
        .vertices_2d
        .iter()
        .rposition(|v| {
            v.color[0] < 0.01 && v.color[1] < 0.01 && v.color[2] < 0.01 && v.color[3] > 0.99
        })
        .expect("default black geo land vertices must exist");
    assert!(
        tricolor_last_land > tricolor_first_non_bw,
        "Geo TriColor must draw beneath land polygons"
    );

    // 6. HexBin (drawn beneath land polygons)
    let mut hb_lon = Vec::new();
    let mut hb_lat = Vec::new();
    for i in 0..80 {
        let a = i as f64;
        hb_lon.push(-110.0 + ((a * 37.0) % 220.0));
        hb_lat.push(-50.0 + ((a * 19.0) % 100.0));
    }
    let mut hexbin_fig = make_geo_fig(GeoProjection::PlateCarree, true);
    hexbin_fig.axes[0].add_series(SeriesSpec::HexBin {
        x: hb_lon,
        y: hb_lat,
        gridsize: 10,
        colormap: "Viridis".into(),
        vmin: None,
        vmax: None,
        norm: ColorNorm::Linear,
        alpha: 0.95,
        label: None,
        zorder: 1,
    });
    let hexbin_scene = SceneCache::build(&hexbin_fig, &solve_layout(&hexbin_fig).unwrap()).unwrap();
    let hb_first_colored = hexbin_scene
        .vertices_2d
        .iter()
        .position(|v| {
            (v.color[0] - v.color[1]).abs() > 0.1 || (v.color[1] - v.color[2]).abs() > 0.1
        })
        .expect("Geo HexBin colored vertices must exist");
    let hb_last_land = hexbin_scene
        .vertices_2d
        .iter()
        .rposition(|v| {
            v.color[0] < 0.01 && v.color[1] < 0.01 && v.color[2] < 0.01 && v.color[3] > 0.99
        })
        .expect("default black geo land vertices must exist");
    assert!(
        hb_last_land > hb_first_colored,
        "Geo HexBin must draw beneath land polygons"
    );
    let hexbin_img = render_rgba(&hexbin_fig, 72.0).unwrap();
    assert!(count_non_bg_pixels(&hexbin_img, [255, 255, 255, 255]) > 500);
}

#[test]
fn polar_series_parity_errorbar_stem_contour_quiver_wgpu() {
    use plotato_core::{AxesProjection, ColorbarExtend, SeriesSpec};
    use std::f64::consts::TAU;

    let make_polar_fig = || {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = AxesProjection::Polar;
        fig.axes[0].set_ylim(0.0, 2.0);
        fig
    };

    let base_fig = make_polar_fig();
    let base_scene = SceneCache::build(&base_fig, &solve_layout(&base_fig).unwrap()).unwrap();
    let base_idx = base_scene.indices_2d.len();

    // 1. Polar ErrorBar (radial yerr + angular xerr + caps + markers)
    let mut eb_fig = make_polar_fig();
    eb_fig.axes[0].add_series(SeriesSpec::ErrorBar {
        x: vec![0.0, 1.0, 2.0, 3.0, 4.5],
        y: vec![0.8, 1.2, 1.5, 1.0, 1.4],
        xerr: Some(vec![0.15, 0.2, 0.12, 0.18, 0.15]),
        yerr: Some(vec![0.2, 0.25, 0.15, 0.2, 0.25]),
        color: Color::from_hex("#dc2626").unwrap(),
        linewidth: 1.2,
        capsize: 3.5,
        xerr_low: None,
        yerr_low: None,
        ecolor: None,
        elinewidth: None,
        capthick: None,
        marker: MarkerShape::Circle,
        markersize: 4.5,
        alpha: 1.0,
        label: Some("PolarErr".into()),
        zorder: 2,
    });
    let eb_scene = SceneCache::build(&eb_fig, &solve_layout(&eb_fig).unwrap()).unwrap();
    assert!(
        eb_scene.indices_2d.len() > base_idx,
        "Polar ErrorBar must emit whisker/arc/cap geometry"
    );
    let eb_img = render_rgba(&eb_fig, 72.0).unwrap();
    assert!(count_non_bg_pixels(&eb_img, [255, 255, 255, 255]) > 200);

    // 2. Polar Stem (non-zero baseline circle + radial stems + markers)
    let mut stem_fig = make_polar_fig();
    stem_fig.axes[0].add_series(SeriesSpec::Stem {
        x: vec![0.3, 1.1, 2.2, 3.5, 5.0],
        y: vec![1.0, 1.6, 1.3, 1.8, 1.1],
        baseline: 0.4,
        line_color: Color::from_hex("#2563eb").unwrap(),
        marker_color: Color::from_hex("#f59e0b").unwrap(),
        linewidth: 1.3,
        markersize: 5.0,
        alpha: 1.0,
        label: Some("PolarStem".into()),
        zorder: 2,
    });
    let stem_scene = SceneCache::build(&stem_fig, &solve_layout(&stem_fig).unwrap()).unwrap();
    assert!(
        stem_scene.indices_2d.len() > base_idx,
        "Polar Stem must emit baseline & stem geometry"
    );
    let stem_img = render_rgba(&stem_fig, 72.0).unwrap();
    assert!(count_non_bg_pixels(&stem_img, [255, 255, 255, 255]) > 200);

    // 3. Polar Contour (filled with all 4 ColorbarExtend modes + unfilled isolines)
    let nt = 13usize;
    let nr = 5usize;
    let thetas: Vec<f64> = (0..nt)
        .map(|i| TAU * (i as f64) / (nt - 1) as f64)
        .collect();
    let rs: Vec<f64> = (0..nr)
        .map(|j| 0.2 + 1.6 * (j as f64) / (nr - 1) as f64)
        .collect();
    let mut zs = Vec::with_capacity(nr * nt);
    for &rv in &rs {
        for &th in &thetas {
            zs.push(rv * th.cos());
        }
    }
    let has_color = |scene: &SceneCache, target: plotato_style::Color| -> bool {
        scene.vertices_2d.iter().any(|v| {
            (v.color[0] - target.r).abs() < 0.015
                && (v.color[1] - target.g).abs() < 0.015
                && (v.color[2] - target.b).abs() < 0.015
                && v.color[3] > 0.9
        })
    };
    for extend in [
        ColorbarExtend::Neither,
        ColorbarExtend::Min,
        ColorbarExtend::Max,
        ColorbarExtend::Both,
    ] {
        let mut cf_fig = make_polar_fig();
        cf_fig.axes[0].add_series(SeriesSpec::Contour {
            x: thetas.clone(),
            y: rs.clone(),
            z: zs.clone(),
            nrows: nr,
            ncols: nt,
            levels: vec![-0.5, 0.0, 0.5],
            filled: true,
            extend,
            colormap: "Viridis".into(),
            vmin: Some(-0.5),
            vmax: Some(0.5),
            linewidth: 0.8,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        let cmap = cf_fig.resolve_colormap("Viridis").unwrap();
        let scene = SceneCache::build(&cf_fig, &solve_layout(&cf_fig).unwrap()).unwrap();
        assert!(
            has_color(&scene, cmap.sample(0.25)) && has_color(&scene, cmap.sample(0.75)),
            "Polar Contourf ({extend:?}): inner bands must be tessellated"
        );
        assert_eq!(
            has_color(&scene, cmap.sample(0.0)),
            matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both),
            "Polar Contourf ({extend:?}): under-range band mismatch"
        );
        assert_eq!(
            has_color(&scene, cmap.sample(1.0)),
            matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both),
            "Polar Contourf ({extend:?}): over-range band mismatch"
        );
    }

    let mut cl_fig = make_polar_fig();
    cl_fig.axes[0].add_series(SeriesSpec::Contour {
        x: thetas,
        y: rs,
        z: zs,
        nrows: nr,
        ncols: nt,
        levels: vec![-0.6, 0.0, 0.6],
        filled: false,
        extend: ColorbarExtend::Neither,
        colormap: "Plasma".into(),
        vmin: Some(-1.0),
        vmax: Some(1.0),
        linewidth: 1.1,
        linestyles: None,
        alpha: 1.0,
        label: None,
        zorder: 2,
    });
    let cl_scene = SceneCache::build(&cl_fig, &solve_layout(&cl_fig).unwrap()).unwrap();
    assert!(
        cl_scene.indices_2d.len() > base_idx,
        "unfilled Polar Contour must emit isoline geometry"
    );
    let cl_img = render_rgba(&cl_fig, 72.0).unwrap();
    assert!(count_non_bg_pixels(&cl_img, [255, 255, 255, 255]) > 200);

    // 4. Polar Quiver (tangent basis (e_theta, e_r), auto + explicit scale)
    let mut q_fig = make_polar_fig();
    q_fig.axes[0].add_series(SeriesSpec::Quiver {
        x: vec![0.0, 1.0, 2.0, std::f64::consts::PI, 4.5, 5.5],
        y: vec![0.8, 1.1, 1.4, 1.0, 1.3, 0.9],
        u: vec![0.4, -0.3, 0.5, 0.2, -0.4, 0.3],
        v: vec![0.3, 0.4, -0.2, 0.5, 0.2, -0.3],
        color: Color::from_hex("#059669").unwrap(),
        scale: None,
        linewidth: 1.1,
        head_length: 4.5,
        head_width: 3.2,
        alpha: 1.0,
        label: Some("PolarQuiver".into()),
        zorder: 2,
    });
    let q_scene = SceneCache::build(&q_fig, &solve_layout(&q_fig).unwrap()).unwrap();
    assert!(
        q_scene.indices_2d.len() > base_idx,
        "Polar Quiver must emit shaft + arrowhead geometry"
    );
    let q_img = render_rgba(&q_fig, 72.0).unwrap();
    assert!(count_non_bg_pixels(&q_img, [255, 255, 255, 255]) > 200);
}

#[test]
fn tufte_spine_bounds_clip_wgpu_spines_and_ticks_preserving_limits() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 5.0, 10.0], vec![25.0, 50.0, 75.0], None)
        .unwrap();
    let ax = fig.axes_mut(0).unwrap();
    ax.config.xlim = Some((0.0, 10.0));
    ax.config.ylim = Some((0.0, 100.0));
    ax.config.xticks = Some(vec![0.0, 2.0, 5.0, 8.0, 10.0]);
    ax.config.yticks = Some(vec![0.0, 20.0, 50.0, 80.0, 100.0]);
    ax.config.grid_x = Some(false);
    ax.config.grid_y = Some(false);

    let img_full = render_rgba_cpu(&fig, 72.0).unwrap();

    let ax = fig.axes_mut(0).unwrap();
    ax.config.x_bounds = Some((2.0, 8.0));
    ax.config.y_bounds = Some((20.0, 80.0));

    let layout = solve_layout(&fig).unwrap();
    let al = &layout.axes[0];
    assert_eq!(al.x_bounds, (0.0, 10.0));
    assert_eq!(al.y_bounds, (0.0, 100.0));
    assert_eq!(al.spine_x_bounds, Some((2.0, 8.0)));
    assert_eq!(al.spine_y_bounds, Some((20.0, 80.0)));

    let scene = SceneCache::build(&fig, &layout).unwrap();
    let label_texts: Vec<&str> = scene.labels.iter().map(|l| l.text.as_str()).collect();
    assert!(label_texts.contains(&"2"));
    assert!(label_texts.contains(&"5"));
    assert!(label_texts.contains(&"8"));
    assert!(label_texts.contains(&"20"));
    assert!(label_texts.contains(&"80"));
    assert!(!label_texts.contains(&"0"));
    assert!(!label_texts.contains(&"10"));
    assert!(!label_texts.contains(&"100"));

    // Verify clipped bottom spine vertices (dark spine color, excluding white background rect)
    // span strictly [expected_sx0, expected_sx1]
    let pb = al.plot_box;
    let expected_sx0 = (pb.x + 0.2 * pb.width) as f32;
    let expected_sx1 = (pb.x + 0.8 * pb.width) as f32;
    let bottom_y = pb.bottom() as f32;
    let bottom_spine_xs: Vec<f32> = scene
        .vertices_2d
        .iter()
        .filter(|v| {
            let is_non_white = v.color[0] < 0.9 || v.color[1] < 0.9 || v.color[2] < 0.9;
            is_non_white
                && (v.pos[1] - bottom_y).abs() < 1.5
                && v.pos[0] >= pb.x as f32 - 0.5
                && v.pos[0] <= pb.right() as f32 + 0.5
        })
        .map(|v| v.pos[0])
        .collect();
    assert!(!bottom_spine_xs.is_empty());
    let min_x = bottom_spine_xs
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min);
    let max_x = bottom_spine_xs
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        (min_x - expected_sx0).abs() < 1.5,
        "bottom spine min_x={min_x} expected ~{expected_sx0} (pb.x={})",
        pb.x
    );
    assert!(
        (max_x - expected_sx1).abs() < 1.5,
        "bottom spine max_x={max_x} expected ~{expected_sx1} (pb.right={})",
        pb.right()
    );

    let img_clipped = render_rgba_cpu(&fig, 72.0).unwrap();
    assert_ne!(
        img_clipped.pixels, img_full.pixels,
        "spine-clipped CPU raster must differ from unclipped render"
    );
}

#[test]
fn wgpu_texture_cache_keys_hash_full_scalar_and_rgba_buffers() {
    use crate::scene::SceneItem;

    // 1. Scalar 112x64 grid with fixed vmin/vmax: mutate inner columns 10..=53 only.
    let nrows = 112usize;
    let ncols = 64usize;
    let data_a = vec![0.25_f64; nrows * ncols];
    let mut data_b = data_a.clone();
    for r in 20..80 {
        for c in 10..=53 {
            data_b[r * ncols + c] = 0.85;
        }
    }

    let make_scalar_fig = |vals: Vec<f64>| {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].add_series(SeriesSpec::GeoRaster {
            values: vals,
            rgba: None,
            nrows,
            ncols,
            x_bounds: (-1.0, 1.0),
            y_bounds: (-1.0, 1.0),
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            interpolation: Interpolation::Bilinear,
            alpha: 1.0,
            label: None,
            zorder: 1,
            source_crs: None,
            affine: None,
        });
        fig
    };

    let fig_a = make_scalar_fig(data_a);
    let fig_b = make_scalar_fig(data_b);
    let scene_a = SceneCache::build(&fig_a, &solve_layout(&fig_a).unwrap()).unwrap();
    let scene_b = SceneCache::build(&fig_b, &solve_layout(&fig_b).unwrap()).unwrap();
    let key_a = scene_a
        .items
        .iter()
        .find_map(|it| match it {
            SceneItem::BatchImage(b) => Some(b.texture_key),
            _ => None,
        })
        .expect("scalar BatchImage A");
    let key_b = scene_b
        .items
        .iter()
        .find_map(|it| match it {
            SceneItem::BatchImage(b) => Some(b.texture_key),
            _ => None,
        })
        .expect("scalar BatchImage B");
    assert_ne!(
        key_a, key_b,
        "scalar texture cache key must change when inner columns 10..=53 mutate"
    );

    // 2. RGBA 48x64 image: mutate interior green channel only.
    let rn = 48usize;
    let cn = 64usize;
    let mut rgba_a = vec![0u8; rn * cn * 4];
    for px in rgba_a.chunks_exact_mut(4) {
        px.copy_from_slice(&[80, 100, 140, 255]);
    }
    let mut rgba_b = rgba_a.clone();
    rgba_b[(24 * cn + 31) * 4 + 1] = 220;

    let make_rgba_fig = |buf: Vec<u8>| {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].add_series(SeriesSpec::GeoRaster {
            values: Vec::new(),
            rgba: Some(buf),
            nrows: rn,
            ncols: cn,
            x_bounds: (-1.0, 1.0),
            y_bounds: (-1.0, 1.0),
            colormap: String::new(),
            vmin: None,
            vmax: None,
            interpolation: Interpolation::Bilinear,
            alpha: 1.0,
            label: None,
            zorder: 1,
            source_crs: None,
            affine: None,
        });
        fig
    };

    let rfig_a = make_rgba_fig(rgba_a);
    let rfig_b = make_rgba_fig(rgba_b);
    let rscene_a = SceneCache::build(&rfig_a, &solve_layout(&rfig_a).unwrap()).unwrap();
    let rscene_b = SceneCache::build(&rfig_b, &solve_layout(&rfig_b).unwrap()).unwrap();
    let rkey_a = rscene_a
        .items
        .iter()
        .find_map(|it| match it {
            SceneItem::BatchImage(b) => Some(b.texture_key),
            _ => None,
        })
        .expect("rgba BatchImage A");
    let rkey_b = rscene_b
        .items
        .iter()
        .find_map(|it| match it {
            SceneItem::BatchImage(b) => Some(b.texture_key),
            _ => None,
        })
        .expect("rgba BatchImage B");
    assert_ne!(
        rkey_a, rkey_b,
        "RGBA texture cache key must change when an interior green channel mutates"
    );
}

#[test]
fn npstere_boundinglat_60_has_zero_pixels_south_of_60n_in_wgpu_and_cpu() {
    use crate::scene::SceneItem;
    use plotato_core::{GeoProjection, GeoRasterConfig, GeoRasterExtent, apply_geo_raster};

    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((4.0, 4.0));
    fig.axes[0].projection = AxesProjection::Geo {
        projection: GeoProjection::NorthPolarStereo { center_lon: 0.0 },
        show_coastlines: false,
        show_graticules: false,
        ocean_color: Some(Color::WHITE),
        land_color: None,
        show_borders: false,
        show_rivers: false,
        center_lon: 0.0,
        lonlim: None,
        latlim: None,
        boundinglat: Some(60.0),
        lon_step: None,
        lat_step: None,
        show_labels: false,
        show_lon_labels: None,
        show_lat_labels: None,
        dms: false,
        show_lakes: false,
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

    let src = vec![0.8_f64; 36 * 72];
    let cfg = GeoRasterConfig {
        colormap: "Plasma".to_string(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        out_rows: 128,
        out_cols: 128,
        ..GeoRasterConfig::default()
    };
    let theme = fig.effective_theme();
    apply_geo_raster(
        &mut fig.axes[0],
        &src,
        36,
        72,
        GeoRasterExtent::global(),
        &cfg,
        &theme,
    )
    .unwrap();

    let layout = solve_layout(&fig).unwrap();
    let scene = SceneCache::build(&fig, &layout).unwrap();
    let batch = scene
        .items
        .iter()
        .find_map(|it| match it {
            SceneItem::BatchImage(b) => Some(b),
            _ => None,
        })
        .expect("npstere GeoRaster BatchImage");
    let pixels = batch.rgba_pixels.as_ref().expect("un-cached RGBA texture");
    let w = batch.width as usize;
    let h = batch.height as usize;
    let proj = GeoProjection::NorthPolarStereo { center_lon: 0.0 };
    let (xmin, xmax, ymin, ymax) =
        plotato_geo::projection_extent_bounds(proj, 0.0, None, None, Some(60.0));
    let dx = (xmax - xmin) / w as f64;
    let dy = (ymax - ymin) / h as f64;

    let mut leaked_south_pixels = 0usize;
    for py in 0..h {
        let y = ymax - (py as f64 + 0.5) * dy;
        for px in 0..w {
            let x = xmin + (px as f64 + 0.5) * dx;
            if let Some((_lon, lat)) = plotato_geo::inverse_project_lonlat_shifted(x, y, proj, 0.0)
                && lat < 60.0 - 1e-3
                && pixels[(py * w + px) * 4 + 3] > 0
            {
                leaked_south_pixels += 1;
            }
        }
    }
    assert_eq!(
        leaked_south_pixels, 0,
        "WGPU GeoRaster texture must have 0 opaque pixels south of boundinglat=60"
    );

    // Also verify CPU PNG renders cleanly with white corners outside the 60N disc
    let cpu_img = render_rgba_cpu(&fig, 72.0).unwrap();
    let cw = cpu_img.width as usize;
    let ch = cpu_img.height as usize;
    for (r, c) in [(2, 2), (2, cw - 3), (ch - 3, 2), (ch - 3, cw - 3)] {
        let off = (r * cw + c) * 4;
        assert!(
            cpu_img.pixels[off] > 240
                && cpu_img.pixels[off + 1] > 240
                && cpu_img.pixels[off + 2] > 240,
            "CPU PNG corner ({r}, {c}) must be white"
        );
    }
}

#[test]
fn filled_x_marker_white_fill_black_edge_has_visible_black_pixels_in_cpu_render() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((3.0, 3.0));
    fig.axes[0].config.xlim = Some((0.0, 2.0));
    fig.axes[0].config.ylim = Some((0.0, 2.0));
    fig.axes[0].config.grid_x = Some(false);
    fig.axes[0].config.grid_y = Some(false);
    fig.axes[0].config.spines = Some(plotato_style::SpineVisibility {
        left: false,
        right: false,
        top: false,
        bottom: false,
    });
    fig.axes[0].config.xticks = Some(vec![]);
    fig.axes[0].config.yticks = Some(vec![]);
    fig.axes[0].add_series(SeriesSpec::Scatter {
        x: vec![1.0],
        y: vec![1.0],
        sizes: vec![400.0], // 20pt diameter XFilled
        color: Color::WHITE,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: MarkerShape::XFilled,
        edgecolor: Some(Color::BLACK),
        edgewidth: 1.5,
        alpha: 1.0,
        label: None,
        zorder: 0,
        source_len: None,
        source_indices: None,
    });

    let img = render_rgba_cpu(&fig, 100.0).unwrap();
    let dark_pixels = img
        .pixels
        .chunks_exact(4)
        .filter(|px| px[3] > 200 && px[0] < 60 && px[1] < 60 && px[2] < 60)
        .count();
    assert!(
        dark_pixels > 40,
        "expected visible black edge pixels for white-filled XFilled marker, got {dark_pixels}"
    );
}

#[test]
fn tri_markers_white_fill_black_edge_render_visible_dark_pixels_in_cpu_render() {
    for shape in [
        MarkerShape::TriDown,
        MarkerShape::TriUp,
        MarkerShape::TriLeft,
        MarkerShape::TriRight,
    ] {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.size_in = Some((3.0, 3.0));
        fig.axes[0].config.xlim = Some((0.0, 2.0));
        fig.axes[0].config.ylim = Some((0.0, 2.0));
        fig.axes[0].config.grid_x = Some(false);
        fig.axes[0].config.grid_y = Some(false);
        fig.axes[0].config.spines = Some(plotato_style::SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        });
        fig.axes[0].config.xticks = Some(vec![]);
        fig.axes[0].config.yticks = Some(vec![]);
        fig.axes[0].add_series(SeriesSpec::Scatter {
            x: vec![1.0],
            y: vec![1.0],
            sizes: vec![400.0],
            color: Color::WHITE,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: shape,
            edgecolor: Some(Color::BLACK),
            edgewidth: 1.5,
            alpha: 1.0,
            label: None,
            zorder: 0,
            source_len: None,
            source_indices: None,
        });
        let img = render_rgba_cpu(&fig, 100.0).unwrap();
        let dark_pixels = img
            .pixels
            .chunks_exact(4)
            .filter(|px| px[3] > 200 && px[0] < 60 && px[1] < 60 && px[2] < 60)
            .count();
        assert!(
            dark_pixels > 25,
            "expected visible black pixels for {shape:?} with white fill + black edgecolor, got {dark_pixels}"
        );
    }
}

#[test]
fn custom_dash_capstyle_contour_linestyles_rounded_bbox_and_hline_over_quadmesh_cpu_and_wgpu() {
    use plotato_core::{AnnotationSpec, ColorbarExtend, PatchSpec};
    use plotato_style::{FontWeight, LineCap, LineStyle};

    // 1. Direct CPU path with custom dash_pattern, dash_offset, capstyle, grid & spine overrides
    let mut fig_line = FigureSpec::subplots(1, 1);
    fig_line.axes[0].series.push(SeriesSpec::Line {
        x: vec![0.0, 1.0, 2.0],
        y: vec![0.2, 0.8, 0.4],
        label: None,
        color: Color::from_hex("#1d4e89").unwrap(),
        linewidth: 3.0,
        linestyle: LineStyle::Solid,
        dash_pattern: Some(vec![8.0, 4.0]),
        dash_offset: Some(2.0),
        capstyle: Some(LineCap::Round),
        marker: MarkerShape::None,
        markersize: 0.0,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        alpha: 1.0,
        step: StepMode::None,
        zorder: 1,
        bounds_override: None,
        exclude_from_bounds: false,
    });
    fig_line.axes[0].config.grid_linestyle = Some(LineStyle::Dashed);
    fig_line.axes[0].config.grid_linewidth = Some(1.0);
    fig_line.axes[0].config.grid_alpha = Some(0.3);
    fig_line.axes[0].config.spine_linewidth = Some(1.5);
    let lay_line = plotato_layout::solve_layout(&fig_line).unwrap();
    assert!(crate::cpu_direct::can_render_direct_cpu(
        &fig_line, &lay_line
    ));
    let img_direct = render_rgba_cpu(&fig_line, 100.0).unwrap();
    let img_wgpu = render_rgba_with_layout(&fig_line, &lay_line, 100.0).unwrap();
    assert!(count_non_bg_pixels(&img_direct, [255, 255, 255, 255]) > 100);
    assert!(count_non_bg_pixels(&img_wgpu, [255, 255, 255, 255]) > 100);

    // 2. QuadMesh + default-zorder bright magenta HLine must show magenta pixels on top in BOTH CPU and WGPU!
    let mut fig_mesh = FigureSpec::subplots(1, 1);
    fig_mesh.axes[0].series.push(SeriesSpec::QuadMesh {
        x_edges: vec![0.0, 1.0, 2.0],
        y_edges: vec![0.0, 1.0, 2.0],
        z: vec![0.0, 0.0, 0.0, 0.0],
        nrows: 2,
        ncols: 2,
        colormap: "Viridis".into(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        alpha: 1.0,
        edgecolor: None,
        linewidth: None,
        label: None,
        zorder: 0,
    });
    fig_mesh.axes[0].patches.push(PatchSpec::HLine {
        y: 1.0,
        xmin_frac: 0.0,
        xmax_frac: 1.0,
        color: Color::from_hex("#ff00ff").unwrap(),
        linewidth: 3.0,
        linestyle: LineStyle::Solid,
        alpha: 1.0,
        label: None,
        zorder: None,
    });
    fig_mesh.axes[0].annotations.push(AnnotationSpec {
        text: "Note".into(),
        x: 1.0,
        y: 1.5,
        color: Some(Color::BLACK),
        font_size: Some(9.0),
        align: TextAlign::Center,
        valign: plotato_style::TextVAlign::Center,
        font_weight: FontWeight::Normal,
        linespacing: None,
        in_axes_fraction: false,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: Some(Color::WHITE),
        bbox_edgecolor: Some(Color::BLACK),
        bbox_pad: 3.0,
        bbox_radius_pt: Some(4.0),
        bbox_linewidth: Some(1.2),
        italic: false,
        clip_on: None,
    });
    fig_mesh.axes[0].series.push(SeriesSpec::Contour {
        x: vec![0.0, 1.0, 2.0],
        y: vec![0.0, 1.0, 2.0],
        z: vec![0.0, 0.5, 1.0, 0.5, 1.0, 1.5, 1.0, 1.5, 2.0],
        nrows: 3,
        ncols: 3,
        levels: vec![0.5, 1.0],
        filled: false,
        extend: ColorbarExtend::Neither,
        colormap: "Greys".into(),
        vmin: Some(0.0),
        vmax: Some(2.0),
        linewidth: 1.2,
        linestyles: Some(vec![LineStyle::Solid, LineStyle::Dashed]),
        alpha: 1.0,
        label: None,
        zorder: 2,
    });
    let lay_mesh = plotato_layout::solve_layout(&fig_mesh).unwrap();
    let img_mesh_cpu = render_rgba_cpu(&fig_mesh, 100.0).unwrap();
    let img_mesh_wgpu = render_rgba_with_layout(&fig_mesh, &lay_mesh, 100.0).unwrap();
    let count_magenta = |img: &RgbaImage| -> usize {
        img.pixels
            .chunks_exact(4)
            .filter(|px| px[3] > 200 && px[0] > 200 && px[1] < 80 && px[2] > 200)
            .count()
    };
    assert!(
        count_magenta(&img_mesh_cpu) > 30,
        "default HLine must be visible above QuadMesh in CPU render, got {} magenta px",
        count_magenta(&img_mesh_cpu)
    );
    assert!(
        count_magenta(&img_mesh_wgpu) > 30,
        "default HLine must be visible above QuadMesh in WGPU render, got {} magenta px",
        count_magenta(&img_mesh_wgpu)
    );

    // 3. Explicit QuadMesh zorder=3 must COVER default-zorder HLine on both CPU and WGPU!
    let mut fig_mesh_z3 = FigureSpec::subplots(1, 1);
    fig_mesh_z3.axes[0].series.push(SeriesSpec::QuadMesh {
        x_edges: vec![0.0, 1.0, 2.0],
        y_edges: vec![0.0, 1.0, 2.0],
        z: vec![0.0, 0.0, 0.0, 0.0],
        nrows: 2,
        ncols: 2,
        colormap: "Viridis".into(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        alpha: 1.0,
        edgecolor: None,
        linewidth: None,
        label: None,
        zorder: 3,
    });
    fig_mesh_z3.axes[0].patches.push(PatchSpec::HLine {
        y: 1.0,
        xmin_frac: 0.0,
        xmax_frac: 1.0,
        color: Color::from_hex("#ff00ff").unwrap(),
        linewidth: 3.0,
        linestyle: LineStyle::Solid,
        alpha: 1.0,
        label: None,
        zorder: None,
    });
    let lay_z3 = plotato_layout::solve_layout(&fig_mesh_z3).unwrap();
    let img_z3_cpu = render_rgba_cpu(&fig_mesh_z3, 100.0).unwrap();
    let img_z3_wgpu = render_rgba_with_layout(&fig_mesh_z3, &lay_z3, 100.0).unwrap();
    assert_eq!(
        count_magenta(&img_z3_cpu),
        0,
        "explicit zorder=3 QuadMesh must cover default HLine on CPU"
    );
    assert_eq!(
        count_magenta(&img_z3_wgpu),
        0,
        "explicit zorder=3 QuadMesh must cover default HLine on WGPU"
    );

    // 4. Odd-length dash [4, 2, 1] on CPU direct must NOT render solid (strictly fewer pixels than solid)
    let make_hline_fig = |pat: Option<Vec<f64>>| {
        let mut f = FigureSpec::subplots(1, 1);
        f.axes[0].config.grid_x = Some(false);
        f.axes[0].config.grid_y = Some(false);
        f.axes[0].series.push(SeriesSpec::Line {
            x: vec![0.0, 10.0],
            y: vec![1.0, 1.0],
            label: None,
            color: Color::from_hex("#ff0000").unwrap(),
            linewidth: 2.5,
            linestyle: LineStyle::Solid,
            dash_pattern: pat,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::None,
            markersize: 0.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 1,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        f
    };
    let count_red = |img: &RgbaImage| -> usize {
        img.pixels
            .chunks_exact(4)
            .filter(|px| px[3] > 200 && px[0] > 200 && px[1] < 80 && px[2] < 80)
            .count()
    };
    let f_solid = make_hline_fig(None);
    let f_odd = make_hline_fig(Some(vec![4.0, 2.0, 1.0]));
    let lay_odd = plotato_layout::solve_layout(&f_odd).unwrap();
    assert!(crate::cpu_direct::can_render_direct_cpu(&f_odd, &lay_odd));
    let px_solid = count_red(&render_rgba_cpu(&f_solid, 100.0).unwrap());
    let px_odd_cpu = count_red(&render_rgba_cpu(&f_odd, 100.0).unwrap());
    let px_odd_wgpu = count_red(&render_rgba_with_layout(&f_odd, &lay_odd, 100.0).unwrap());
    assert!(
        px_odd_cpu > 20 && px_odd_cpu < (px_solid as f64 * 0.75) as usize,
        "odd dash [4,2,1] on CPU direct must be dashed, not solid (odd={px_odd_cpu}, solid={px_solid})"
    );
    assert!(
        px_odd_wgpu > 20 && px_odd_wgpu < (px_solid as f64 * 0.75) as usize,
        "odd dash [4,2,1] on WGPU must be dashed (odd={px_odd_wgpu}, solid={px_solid})"
    );

    // 5. Asymmetric ErrorBar with elinewidth=0.2 vs capthick=3.0 on CPU direct & WGPU
    let make_eb_fig = |ct: f64| {
        let mut f = FigureSpec::subplots(1, 1);
        f.axes[0].config.grid_x = Some(false);
        f.axes[0].config.grid_y = Some(false);
        f.axes[0].series.push(SeriesSpec::ErrorBar {
            x: vec![1.0, 2.0],
            y: vec![5.0, 5.0],
            xerr: None,
            yerr: Some(vec![0.5, 0.5]),
            xerr_low: None,
            yerr_low: Some(vec![3.0, 3.0]),
            color: Color::BLACK,
            ecolor: Some(Color::from_hex("#ff0000").unwrap()),
            linewidth: 0.0,
            elinewidth: Some(0.2),
            capsize: 8.0,
            capthick: Some(ct),
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        f
    };
    let f_thin_cap = make_eb_fig(0.2);
    let f_thick_cap = make_eb_fig(3.0);
    let lay_thick = plotato_layout::solve_layout(&f_thick_cap).unwrap();
    assert!(crate::cpu_direct::can_render_direct_cpu(
        &f_thick_cap,
        &lay_thick
    ));
    let red_thin_cpu = count_red(&render_rgba_cpu(&f_thin_cap, 100.0).unwrap());
    let red_thick_cpu = count_red(&render_rgba_cpu(&f_thick_cap, 100.0).unwrap());
    assert!(
        red_thick_cpu > red_thin_cpu * 2,
        "capthick=3.0 must draw significantly thicker caps than 0.2 on CPU direct ({red_thick_cpu} vs {red_thin_cpu})"
    );
    let red_thin_wgpu = count_red(
        &render_rgba_with_layout(
            &f_thin_cap,
            &plotato_layout::solve_layout(&f_thin_cap).unwrap(),
            100.0,
        )
        .unwrap(),
    );
    let red_thick_wgpu =
        count_red(&render_rgba_with_layout(&f_thick_cap, &lay_thick, 100.0).unwrap());
    assert!(
        red_thick_wgpu > red_thin_wgpu * 2,
        "capthick=3.0 must draw significantly thicker caps than 0.2 on WGPU ({red_thick_wgpu} vs {red_thin_wgpu})"
    );
}

#[test]
fn errorbar_nan_one_sided_arm_draws_only_upper_or_lower_on_cpu_and_wgpu() {
    let make_fig = |yerr: Option<Vec<f64>>, yerr_low: Option<Vec<f64>>| {
        let mut f = FigureSpec::subplots(1, 1);
        f.axes[0].config.grid_x = Some(false);
        f.axes[0].config.grid_y = Some(false);
        f.axes[0].config.xlim = Some((0.0, 1.0));
        f.axes[0].config.ylim = Some((0.0, 1.0));
        f.axes[0].series.push(SeriesSpec::ErrorBar {
            x: vec![0.5],
            y: vec![0.5],
            xerr: None,
            yerr,
            xerr_low: None,
            yerr_low,
            color: Color::BLACK,
            ecolor: Some(Color::from_hex("#ff0000").unwrap()),
            linewidth: 0.0,
            elinewidth: Some(2.0),
            capsize: 6.0,
            capthick: Some(2.0),
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        f
    };

    let count_red_halves =
        |img: &RgbaImage, pb: plotato_layout::Rect, dpi: f64| -> (usize, usize) {
            let x0 = pt_to_px(pb.x, dpi).floor() as u32;
            let x1 = (pt_to_px(pb.right(), dpi).ceil() as u32).min(img.width);
            let y0 = pt_to_px(pb.y, dpi).floor() as u32;
            let y1 = (pt_to_px(pb.bottom(), dpi).ceil() as u32).min(img.height);
            let mid_y = pt_to_px(pb.y + 0.5 * pb.height, dpi).round() as u32;
            let mut upper = 0usize;
            let mut lower = 0usize;
            for py in y0..y1 {
                for px in x0..x1 {
                    let idx = ((py * img.width + px) * 4) as usize;
                    let r = img.pixels[idx];
                    let g = img.pixels[idx + 1];
                    let b = img.pixels[idx + 2];
                    let a = img.pixels[idx + 3];
                    if a > 200 && r > 200 && g < 80 && b < 80 {
                        if py + 3 < mid_y {
                            upper += 1;
                        } else if py > mid_y + 3 {
                            lower += 1;
                        }
                    }
                }
            }
            (upper, lower)
        };

    // Upper-only: yerr=[0.4], yerr_low=[NaN]
    let f_up = make_fig(Some(vec![0.4]), Some(vec![f64::NAN]));
    let lay_up = plotato_layout::solve_layout(&f_up).unwrap();
    assert!(crate::cpu_direct::can_render_direct_cpu(&f_up, &lay_up));
    let (up_cpu, dn_cpu) = count_red_halves(
        &render_rgba_cpu(&f_up, 100.0).unwrap(),
        lay_up.axes[0].plot_box,
        100.0,
    );
    assert!(
        up_cpu > 15 && dn_cpu == 0,
        "CPU direct upper-only NaN errorbar must draw only upper arm (upper={up_cpu}, lower={dn_cpu})"
    );
    let (up_wgpu, dn_wgpu) = count_red_halves(
        &render_rgba_with_layout(&f_up, &lay_up, 100.0).unwrap(),
        lay_up.axes[0].plot_box,
        100.0,
    );
    assert!(
        up_wgpu > 15 && dn_wgpu == 0,
        "WGPU upper-only NaN errorbar must draw only upper arm (upper={up_wgpu}, lower={dn_wgpu})"
    );

    // Lower-only: yerr=[NaN], yerr_low=[0.4]
    let f_dn = make_fig(Some(vec![f64::NAN]), Some(vec![0.4]));
    let lay_dn = plotato_layout::solve_layout(&f_dn).unwrap();
    let (up_cpu2, dn_cpu2) = count_red_halves(
        &render_rgba_cpu(&f_dn, 100.0).unwrap(),
        lay_dn.axes[0].plot_box,
        100.0,
    );
    assert!(
        dn_cpu2 > 15 && up_cpu2 == 0,
        "CPU direct lower-only NaN errorbar must draw only lower arm (upper={up_cpu2}, lower={dn_cpu2})"
    );
    let (up_wgpu2, dn_wgpu2) = count_red_halves(
        &render_rgba_with_layout(&f_dn, &lay_dn, 100.0).unwrap(),
        lay_dn.axes[0].plot_box,
        100.0,
    );
    assert!(
        dn_wgpu2 > 15 && up_wgpu2 == 0,
        "WGPU lower-only NaN errorbar must draw only lower arm (upper={up_wgpu2}, lower={dn_wgpu2})"
    );
}

#[test]
fn projected_utm_and_rotated_georaster_wgpu_cpu_pdf_parity_and_cache_invalidation() {
    use crate::scene::SceneItem;
    use plotato_core::{
        GeoProjection, GeoRasterConfig, GeoRasterExtent, InputCrs, apply_geo_raster,
    };

    let make_geo_fig =
        |proj: GeoProjection, lonlim: Option<(f64, f64)>, latlim: Option<(f64, f64)>| {
            let mut fig = FigureSpec::subplots(1, 1);
            fig.size_in = Some((4.0, 3.0));
            fig.axes[0].projection = AxesProjection::Geo {
                projection: proj,
                show_coastlines: false,
                show_graticules: false,
                ocean_color: Some(Color::WHITE),
                land_color: None,
                show_borders: false,
                show_rivers: false,
                center_lon: 0.0,
                lonlim,
                latlim,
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
            fig
        };

    // 1. Projected UTM 31N GeoRaster on PlateCarree (CPU vs WGPU vs PDF parity)
    let mut fig_utm = make_geo_fig(
        GeoProjection::PlateCarree,
        Some((-4.0, 10.0)),
        Some((44.0, 54.0)),
    );
    let utm31n = InputCrs::from_epsg(32631).unwrap();
    let src_rows = 32;
    let src_cols = 32;
    let mut src_utm = vec![0.0; src_rows * src_cols];
    for r in 0..src_rows {
        for c in 0..src_cols {
            src_utm[r * src_cols + c] = (r + c) as f64 / (src_rows + src_cols) as f64;
        }
    }
    let cfg_utm = GeoRasterConfig {
        colormap: "Viridis".to_string(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        out_rows: 80,
        out_cols: 120,
        source_crs: utm31n,
        affine: None,
        ..GeoRasterConfig::default()
    };
    let theme = fig_utm.effective_theme();
    apply_geo_raster(
        &mut fig_utm.axes[0],
        &src_utm,
        src_rows,
        src_cols,
        GeoRasterExtent::new(200_000.0, 800_000.0, 5_100_000.0, 5_700_000.0),
        &cfg_utm,
        &theme,
    )
    .unwrap();

    // Verify backwards-compatible serde roundtrip with source_crs & affine
    let json_utm = fig_utm.to_json().unwrap();
    let parsed_utm = FigureSpec::from_json(&json_utm).unwrap();
    assert_eq!(parsed_utm.axes[0].series.len(), 1);

    let lay_utm = solve_layout(&fig_utm).unwrap();
    let cpu_utm = render_rgba_cpu(&fig_utm, 72.0).unwrap();
    let wgpu_utm = render_rgba_with_layout(&fig_utm, &lay_utm, 72.0).unwrap();
    assert_eq!(cpu_utm.width, wgpu_utm.width);
    assert_eq!(cpu_utm.height, wgpu_utm.height);
    // Count non-white pixels in both CPU and WGPU renders (must match closely!)
    let non_white = |img: &RgbaImage| -> usize {
        img.pixels
            .chunks_exact(4)
            .filter(|px| px[0] < 240 || px[1] < 240 || px[2] < 240)
            .count()
    };
    let nw_cpu = non_white(&cpu_utm);
    let nw_wgpu = non_white(&wgpu_utm);
    assert!(
        nw_cpu > 500 && nw_wgpu > 500,
        "UTM raster must render visibly (cpu={nw_cpu}, wgpu={nw_wgpu})"
    );
    let rel_diff = (nw_cpu as f64 - nw_wgpu as f64).abs() / (nw_cpu.max(1) as f64);
    assert!(
        rel_diff < 0.08,
        "UTM CPU vs WGPU non-white pixel parity drifted: cpu={nw_cpu}, wgpu={nw_wgpu} (rel_diff={rel_diff:.3})"
    );

    // 2. Rotated GeoTIFF affine on PlateCarree (CPU vs WGPU parity)
    let mut fig_rot = make_geo_fig(
        GeoProjection::PlateCarree,
        Some((0.0, 20.0)),
        Some((35.0, 55.0)),
    );
    let theta = 25.0_f64.to_radians();
    let px = 0.25;
    let rot_affine = [
        6.0,
        px * theta.cos(),
        px * theta.sin(),
        47.0,
        px * theta.sin(),
        -px * theta.cos(),
    ];
    let cfg_rot = GeoRasterConfig {
        colormap: "Plasma".to_string(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        out_rows: 80,
        out_cols: 80,
        source_crs: InputCrs::Geographic,
        affine: Some(rot_affine),
        ..GeoRasterConfig::default()
    };
    let theme_rot = fig_rot.effective_theme();
    apply_geo_raster(
        &mut fig_rot.axes[0],
        &src_utm,
        src_rows,
        src_cols,
        GeoRasterExtent::global(),
        &cfg_rot,
        &theme_rot,
    )
    .unwrap();
    let lay_rot = solve_layout(&fig_rot).unwrap();
    let cpu_rot = render_rgba_cpu(&fig_rot, 72.0).unwrap();
    let wgpu_rot = render_rgba_with_layout(&fig_rot, &lay_rot, 72.0).unwrap();
    let nw_rot_cpu = non_white(&cpu_rot);
    let nw_rot_wgpu = non_white(&wgpu_rot);
    assert!(nw_rot_cpu > 300 && nw_rot_wgpu > 300);
    let rel_rot_diff = (nw_rot_cpu as f64 - nw_rot_wgpu as f64).abs() / (nw_rot_cpu.max(1) as f64);
    assert!(
        rel_rot_diff < 0.08,
        "Rotated affine CPU vs WGPU parity drifted: cpu={nw_rot_cpu}, wgpu={nw_rot_wgpu}"
    );

    // 3. WGPU texture cache key MUST invalidate when `source_crs` or `affine` changes,
    // even if the pixel buffer is identical!
    let extract_key = |fig: &FigureSpec| -> u64 {
        let lay = solve_layout(fig).unwrap();
        let sc = SceneCache::build(fig, &lay).unwrap();
        sc.items
            .iter()
            .find_map(|it| match it {
                SceneItem::BatchImage(b) => Some(b.texture_key),
                _ => None,
            })
            .expect("BatchImage")
    };
    let make_meta_fig = |source_crs: Option<InputCrs>, affine: Option<[f64; 6]>, is_rgba: bool| {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].add_series(SeriesSpec::GeoRaster {
            values: if is_rgba {
                Vec::new()
            } else {
                vec![0.5; 16 * 16]
            },
            rgba: is_rgba.then(|| vec![128u8; 16 * 16 * 4]),
            nrows: 16,
            ncols: 16,
            x_bounds: (-1.0, 1.0),
            y_bounds: (-1.0, 1.0),
            colormap: if is_rgba {
                String::new()
            } else {
                "Viridis".into()
            },
            vmin: (!is_rgba).then_some(0.0),
            vmax: (!is_rgba).then_some(1.0),
            interpolation: Interpolation::Bilinear,
            alpha: 1.0,
            label: None,
            zorder: 1,
            source_crs,
            affine,
        });
        fig
    };
    for is_rgba in [false, true] {
        let k_base = extract_key(&make_meta_fig(None, None, is_rgba));
        let k_utm = extract_key(&make_meta_fig(Some(utm31n), None, is_rgba));
        let k_3857 = extract_key(&make_meta_fig(Some(InputCrs::WebMercator), None, is_rgba));
        let k_aff = extract_key(&make_meta_fig(None, Some(rot_affine), is_rgba));
        assert_ne!(
            k_base, k_utm,
            "cache key must change with source_crs (rgba={is_rgba})"
        );
        assert_ne!(
            k_utm, k_3857,
            "cache key must distinguish UTM vs 3857 (rgba={is_rgba})"
        );
        assert_ne!(
            k_base, k_aff,
            "cache key must change with affine (rgba={is_rgba})"
        );
    }
}

#[test]
fn text_mode_plain_renders_dollars_literally_in_cpu_and_wgpu() {
    let mut fig_plain = FigureSpec::subplots(1, 1)
        .with_text_mode(plotato_core::TextMode::Plain)
        .with_suptitle("Cost: $5 to $10");
    fig_plain.size_in = Some((3.5, 2.5));
    fig_plain
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    fig_plain
        .axes_mut(0)
        .unwrap()
        .set_xlabel(r"Literal $\frac{a}{b}$");

    let mut fig_math = fig_plain.clone();
    fig_math.text_mode = plotato_core::TextMode::MathText;

    let cpu_plain = render_rgba_cpu(&fig_plain, 96.0).unwrap();
    let cpu_math = render_rgba_cpu(&fig_math, 96.0).unwrap();
    assert_eq!(cpu_plain.width, cpu_math.width);
    assert_eq!(cpu_plain.height, cpu_math.height);
    assert_ne!(
        cpu_plain.pixels, cpu_math.pixels,
        "CPU raster Plain mode must render `$` literally rather than parsing mathtext"
    );

    if let (Ok(gpu_plain), Ok(gpu_math)) =
        (render_rgba(&fig_plain, 96.0), render_rgba(&fig_math, 96.0))
    {
        assert_ne!(
            gpu_plain.pixels, gpu_math.pixels,
            "WGPU raster Plain mode must render `$` literally rather than parsing mathtext"
        );
    }
}

#[test]
fn default_zorder_rect_behind_zorder5_scatter_and_independent_spine_tick_colors_cpu_wgpu() {
    use plotato_core::PatchSpec;
    use plotato_layout::solve_layout;
    use plotato_style::SpineVisibility;

    // 1. Default-zorder (None) white Rectangle behind zorder=5 red diamond Scatter
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((3.5, 2.5));
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.config.xlim = Some((0.0, 1.0));
        ax.config.ylim = Some((0.0, 1.0));
        ax.config.grid_x = Some(false);
        ax.config.grid_y = Some(false);
        ax.config.spines = Some(SpineVisibility {
            top: false,
            right: false,
            bottom: false,
            left: false,
        });
        ax.config.xticks = Some(vec![]);
        ax.config.yticks = Some(vec![]);
        ax.add_patch(PatchSpec::Rect {
            x: 0.1,
            y: 0.1,
            width: 0.8,
            height: 0.8,
            facecolor: Color::WHITE,
            edgecolor: Some(Color::BLACK),
            edgewidth: 1.0,
            alpha: 1.0,
            hatch: HatchPattern::None,
            zorder: Some(1),
        });
        ax.add_series(SeriesSpec::Scatter {
            x: vec![0.45, 0.55],
            y: vec![0.5, 0.5],
            sizes: vec![400.0],
            color: Color::from_hex("#ee1111").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Diamond,
            edgecolor: None,
            edgewidth: 0.6,
            alpha: 1.0,
            label: None,
            zorder: 5,
            source_len: None,
            source_indices: None,
        });
    }

    let count_red = |img: &RgbaImage| -> usize {
        img.pixels
            .chunks_exact(4)
            .filter(|px| px[0] > 180 && px[1] < 80 && px[2] < 80 && px[3] > 200)
            .count()
    };

    let layout = solve_layout(&fig).unwrap();
    let cpu_direct = render_rgba_cpu(&fig, 100.0).unwrap();
    let cpu_svg = crate::cpu::render_rgba_cpu_svg_fallback(&fig, &layout, 100.0).unwrap();
    assert!(
        count_red(&cpu_direct) > 100,
        "CPU direct must show zorder=5 scatter over default-zorder Rect, got {}",
        count_red(&cpu_direct)
    );
    assert!(
        count_red(&cpu_svg) > 100,
        "CPU SVG fallback must show zorder=5 scatter over default-zorder Rect, got {}",
        count_red(&cpu_svg)
    );
    if let Ok(gpu) = render_rgba(&fig, 100.0) {
        assert!(
            count_red(&gpu) > 100,
            "WGPU must show zorder=5 scatter over default-zorder Rect, got {}",
            count_red(&gpu)
        );
    }

    // 2. Explicit zorder=6 white Rectangle MUST hide zorder=5 red scatter
    let mut fig_cover = fig.clone();
    if let PatchSpec::Rect { zorder, .. } = &mut fig_cover.axes_mut(0).unwrap().patches[0] {
        *zorder = Some(6);
    }
    assert_eq!(
        count_red(&render_rgba_cpu(&fig_cover, 100.0).unwrap()),
        0,
        "zorder=6 Rect must hide zorder=5 scatter on CPU direct"
    );
    if let Ok(gpu_cov) = render_rgba(&fig_cover, 100.0) {
        assert_eq!(
            count_red(&gpu_cov),
            0,
            "zorder=6 Rect must hide zorder=5 scatter on WGPU"
        );
    }

    // 3. Independent bottom spine (red), x ticks (blue), x tick labels (orange), xlabel (green)
    let mut fig_cols = FigureSpec::subplots(1, 1);
    fig_cols.size_in = Some((4.0, 3.0));
    fig_cols
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    {
        let ax = fig_cols.axes_mut(0).unwrap();
        ax.config.spine_color_bottom = Some(Color::from_hex("#ee0000").unwrap());
        ax.config.spine_lw_bottom = Some(2.5);
        ax.config.tick_color_x = Some(Color::from_hex("#0000ee").unwrap());
        ax.config.xtick_len_pt = Some(8.0);
        ax.config.xtick_width_pt = Some(2.0);
        ax.config.tick_label_color_x = Some(Color::from_hex("#dd8800").unwrap());
        ax.config.xlabel = Some(r"$A \longrightarrow B \diamond$".into());
        ax.config.xlabel_color = Some(Color::from_hex("#009900").unwrap());
    }
    let check_4_colors = |img: &RgbaImage, tag: &str| {
        let mut red = 0usize;
        let mut blue = 0usize;
        let mut orange = 0usize;
        let mut green = 0usize;
        for px in img.pixels.chunks_exact(4) {
            if px[3] < 120 {
                continue;
            }
            if px[0] > 180 && px[1] < 70 && px[2] < 70 {
                red += 1;
            } else if px[2] > 180 && px[0] < 70 && px[1] < 70 {
                blue += 1;
            } else if px[0] > 170 && px[1] > 80 && px[1] < 170 && px[2] < 60 {
                orange += 1;
            } else if px[1] > 110 && px[0] < 70 && px[2] < 70 {
                green += 1;
            }
        }
        assert!(red > 20, "[{tag}] missing red bottom spine ({red})");
        assert!(blue > 10, "[{tag}] missing blue x ticks ({blue})");
        assert!(
            orange > 10,
            "[{tag}] missing orange x tick labels ({orange})"
        );
        assert!(green > 10, "[{tag}] missing green xlabel ({green})");
    };
    let layout_cols = solve_layout(&fig_cols).unwrap();
    check_4_colors(&render_rgba_cpu(&fig_cols, 120.0).unwrap(), "cpu_direct");
    check_4_colors(
        &crate::cpu::render_rgba_cpu_svg_fallback(&fig_cols, &layout_cols, 120.0).unwrap(),
        "cpu_svg",
    );
    if let Ok(gpu_cols) = render_rgba(&fig_cols, 120.0) {
        check_4_colors(&gpu_cols, "wgpu");
    }
}

fn legend_text_color_fig() -> FigureSpec {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("Alpha"))
        .unwrap();
    fig.add_line(0, vec![0.0, 1.0], vec![1.0, 0.0], Some("Beta"))
        .unwrap();
    fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);
    fig
}

fn set_legend_text_colors(fig: &mut FigureSpec, label: Option<Color>, entry1: Option<Color>) {
    if let Some(plotato_core::GuideSpec::Legend {
        entries,
        label_color,
        ..
    }) = fig.guides.last_mut()
    {
        *label_color = label;
        entries[1].text_color = entry1;
    }
}

#[test]
fn tessellated_legend_labels_use_text_color_overrides() {
    let pink = Color::from_hex("#ff00aa").unwrap();
    let teal = Color::from_hex("#00aabb").unwrap();
    let mut fig = legend_text_color_fig();
    let label_color_of = |fig: &FigureSpec, text: &str| {
        let lay = solve_layout(fig).unwrap();
        let scene = crate::tessellate::build_scene(fig, &lay, &RenderOptions::default()).unwrap();
        scene
            .labels
            .iter()
            .find(|l| l.text == text)
            .map(|l| l.color)
            .unwrap()
    };
    let theme_ink = fig.theme.label_color;
    assert_eq!(label_color_of(&fig, "Alpha"), theme_ink);
    set_legend_text_colors(&mut fig, Some(pink), Some(teal));
    assert_eq!(label_color_of(&fig, "Alpha"), pink);
    assert_eq!(label_color_of(&fig, "Beta"), teal);
}

#[test]
fn cpu_direct_legend_labels_use_text_color_overrides() {
    let magenta = Color::from_hex("#ff00ff").unwrap();
    let count_magenta = |img: &RgbaImage| {
        img.pixels
            .chunks_exact(4)
            .filter(|px| px[0] > 200 && px[1] < 80 && px[2] > 200)
            .count()
    };
    let mut fig = legend_text_color_fig();
    let lay = solve_layout(&fig).unwrap();
    assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &lay));
    let base = crate::cpu_direct::render_rgba_cpu_direct(&fig, &lay, 150.0).unwrap();
    assert_eq!(count_magenta(&base), 0);

    set_legend_text_colors(&mut fig, None, Some(magenta));
    let lay = solve_layout(&fig).unwrap();
    let img = crate::cpu_direct::render_rgba_cpu_direct(&fig, &lay, 150.0).unwrap();
    assert!(
        count_magenta(&img) > 5,
        "per-entry text_color ignored by cpu_direct"
    );

    set_legend_text_colors(&mut fig, Some(magenta), None);
    let lay = solve_layout(&fig).unwrap();
    let img2 = crate::cpu_direct::render_rgba_cpu_direct(&fig, &lay, 150.0).unwrap();
    assert!(
        count_magenta(&img2) > count_magenta(&img),
        "legend-wide label_color should recolor both labels"
    );
}

#[test]
fn thick_line_default_capstyle_matches_across_svg_cpu_direct_and_wgpu() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((3.0, 1.5));
    fig.axes[0].config.grid_x = Some(false);
    fig.axes[0].config.grid_y = Some(false);
    fig.axes[0].config.xlim = Some((0.0, 10.0));
    fig.axes[0].config.ylim = Some((0.0, 2.0));
    fig.axes[0].config.spines = Some(plotato_style::SpineVisibility {
        left: false,
        right: false,
        top: false,
        bottom: false,
    });
    fig.axes[0].config.xticks = Some(vec![]);
    fig.axes[0].config.yticks = Some(vec![]);
    fig.axes[0].series.push(SeriesSpec::Line {
        x: vec![2.0, 8.0],
        y: vec![1.0, 1.0],
        label: None,
        color: Color::from_hex("#cc1122").unwrap(),
        linewidth: 16.0,
        linestyle: LineStyle::Solid,
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        marker: MarkerShape::None,
        markersize: 0.0,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        alpha: 1.0,
        step: StepMode::None,
        zorder: 2,
        bounds_override: None,
        exclude_from_bounds: false,
    });

    let dpi = 96.0;
    let lay = solve_layout(&fig).unwrap();
    assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &lay));
    let img_cpu = crate::cpu_direct::render_rgba_cpu_direct(&fig, &lay, dpi).unwrap();
    let img_wgpu = render_rgba_with_layout(&fig, &lay, dpi).unwrap();

    // Rasterize SVG through resvg at the exact same DPI to verify SVG-vs-PNG cap parity
    let svg = plotato_export_svg::render_svg_with_layout(&fig, &lay).unwrap();
    let tree = resvg::usvg::Tree::from_str(&svg, &resvg::usvg::Options::default()).unwrap();
    let mut pixmap = resvg::tiny_skia::Pixmap::new(img_cpu.width, img_cpu.height).unwrap();
    pixmap.fill(resvg::tiny_skia::Color::WHITE);
    let sx = img_cpu.width as f32 / tree.size().width();
    let sy = img_cpu.height as f32 / tree.size().height();
    resvg::render(
        &tree,
        resvg::tiny_skia::Transform::from_scale(sx, sy),
        &mut pixmap.as_mut(),
    );
    let img_svg = RgbaImage {
        width: img_cpu.width,
        height: img_cpu.height,
        pixels: pixmap.take(),
    };

    let red_x_span = |img: &RgbaImage| -> (u32, u32) {
        let mut min_x = u32::MAX;
        let mut max_x = 0u32;
        for y in 0..img.height {
            for x in 0..img.width {
                let base = ((y * img.width + x) * 4) as usize;
                let px = &img.pixels[base..base + 4];
                if px[0] > 160 && px[1] < 80 && px[2] < 80 {
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                }
            }
        }
        (min_x, max_x)
    };

    let (svg_lo, svg_hi) = red_x_span(&img_svg);
    let (cpu_lo, cpu_hi) = red_x_span(&img_cpu);
    let (wgpu_lo, wgpu_hi) = red_x_span(&img_wgpu);

    let svg_len = svg_hi.saturating_sub(svg_lo) as i32;
    let cpu_len = cpu_hi.saturating_sub(cpu_lo) as i32;
    let wgpu_len = wgpu_hi.saturating_sub(wgpu_lo) as i32;

    assert!(
        (wgpu_len - svg_len).abs() <= 2 && (wgpu_len - cpu_len).abs() <= 2,
        "thick line endpoint span mismatch: svg=({svg_lo}..={svg_hi}, len={svg_len}), \
         cpu_direct=({cpu_lo}..={cpu_hi}, len={cpu_len}), \
         wgpu=({wgpu_lo}..={wgpu_hi}, len={wgpu_len})"
    );
    // Also verify the cap actually extends past the butt-cap span (data span 2..8 out of 0..10)
    let pb = lay.axes[0].plot_box;
    let scale = dpi / 72.0;
    let butt_len_px = (0.6 * pb.width * scale).round() as i32;
    let round_extra_px = (16.0 * scale).round() as i32;
    assert!(
        wgpu_len >= butt_len_px + round_extra_px - 3,
        "wgpu default capstyle must include round caps (wgpu_len={wgpu_len}, butt={butt_len_px}, extra={round_extra_px})"
    );
}

#[test]
fn issue_95_tick_rotation_ccw_positive_and_issue_97_auto_cpu_fallback() {
    // Issue #95: xrotation=90 / yrotation=90 propagate as -90 deg (CCW) into SceneCache TextLabels
    let mut rot_fig = FigureSpec::subplots(1, 1);
    rot_fig.size_in = Some((4.0, 2.5));
    rot_fig
        .add_bar(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 3.0], 0.8, None)
        .unwrap();
    {
        let ax = rot_fig.axes_mut(0).unwrap();
        ax.config.xticks = Some(vec![0.0, 1.0, 2.0]);
        ax.config.xticklabels = Some(vec!["Alpha".into(), "Beta".into(), "Gamma".into()]);
        ax.config.tick_rotation_x = 90.0;
        ax.config.tick_rotation_y = 45.0;
    }
    let rot_lay = solve_layout(&rot_fig).unwrap();
    let scene = SceneCache::build(&rot_fig, &rot_lay).unwrap();
    let alpha_lbl = scene
        .labels
        .iter()
        .find(|l| l.text == "Alpha")
        .expect("Alpha tick label in SceneCache");
    assert!(
        (alpha_lbl.rotation_deg - (-90.0)).abs() < 1e-6,
        "xrotation=90 must map to -90 deg screen rotation, got {}",
        alpha_lbl.rotation_deg
    );
    assert_eq!(alpha_lbl.align, TextAlign::Right);
    assert!(
        scene
            .labels
            .iter()
            .any(|l| (l.rotation_deg - (-45.0)).abs() < 1e-6),
        "yrotation=45 must map to -45 deg screen rotation"
    );

    // Issue #97: auto raster falls back transparently to CPU on NoAdapter and request_device failure
    let opts = RenderOptions::quality(96.0);
    let cpu_ref = render_rgba_cpu(&rot_fig, 96.0).unwrap();

    let fallback_no_adapter =
        render_rgba_auto_with_gpu_fn(&rot_fig, &opts, |_, _, _| Err(WgpuError::NoAdapter))
            .expect("NoAdapter must transparently fall back to CPU rasterizer");
    assert_eq!(fallback_no_adapter.width, cpu_ref.width);
    assert_eq!(fallback_no_adapter.height, cpu_ref.height);
    assert_eq!(fallback_no_adapter.pixels, cpu_ref.pixels);

    let fallback_dev_init = render_rgba_auto_with_gpu_fn(&rot_fig, &opts, |_, _, _| {
        Err(WgpuError::Device("request_device failed: headless".into()))
    })
    .expect("request_device failure must transparently fall back to CPU rasterizer");
    assert_eq!(fallback_dev_init.pixels, cpu_ref.pixels);

    // Non-adapter device errors (e.g. buffer overflow) must still propagate
    let overflow_err = render_rgba_auto_with_gpu_fn(&rot_fig, &opts, |_, _, _| {
        Err(WgpuError::Device(
            "pixel buffer size overflow for 999999x999999".into(),
        ))
    });
    assert!(
        overflow_err.is_err(),
        "non-adapter device error must not be silently swallowed"
    );

    // End-to-end auto PNG helper succeeds cleanly
    let png = render_png_auto_with_options(&rot_fig, &opts).unwrap();
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
}
