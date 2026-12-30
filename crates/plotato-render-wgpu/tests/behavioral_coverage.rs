#[cfg(feature = "wgpu")]
use plotato_core::Camera3D;
use plotato_core::{
    AxesProjection, ColorNorm, ColorbarExtend, ColorbarInset, ColorbarInsetLoc, FigureSpec,
    GeoProjection, GuideAlign, GuideSpec, GuideTarget, Interpolation, LegendLocation, PolarConfig,
    RenderOptions, ScaleKind, SeriesSpec, Side, StepMode,
};
use plotato_layout::solve_layout;
use plotato_render_wgpu::{
    CpuRasterBackend, RgbaImage, WgpuError, can_render_direct_cpu, is_gpu_unavailable_error,
    render_png_cpu, render_rgba_auto_with_options, render_rgba_cpu, render_rgba_cpu_direct,
};
#[cfg(feature = "wgpu")]
use plotato_render_wgpu::{RetainedGpuScene, SceneCache};
use plotato_style::{Color, FontWeight, LineStyle, MarkerShape, TickDirection};
use std::io::Cursor;

fn assert_decoded_png_non_blank(png_bytes: &[u8], expected_w: u32, expected_h: u32, context: &str) {
    let decoder = png::Decoder::new(Cursor::new(png_bytes));
    let mut reader = decoder
        .read_info()
        .unwrap_or_else(|e| panic!("{context}: invalid PNG stream: {e}"));
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader
        .next_frame(&mut buf)
        .unwrap_or_else(|e| panic!("{context}: failed decoding PNG frame: {e}"));
    assert_eq!(info.width, expected_w, "{context}: PNG width mismatch");
    assert_eq!(info.height, expected_h, "{context}: PNG height mismatch");
    let pixels = &buf[..info.buffer_size()];
    let bpp = info.color_type.samples() * (info.bit_depth as usize / 8);
    assert!(bpp >= 3 && pixels.len() >= bpp * 2);
    let first = &pixels[..bpp];
    assert!(
        pixels.chunks_exact(bpp).any(|px| px != first),
        "{context}: decoded PNG pixels are completely uniform"
    );
    // Verify interior plot region also contains non-background pixels
    let row_bytes = info.width as usize * bpp;
    let y0 = (info.height as usize) / 4;
    let y1 = ((info.height as usize) * 3) / 4;
    let x0 = (info.width as usize) / 4;
    let x1 = ((info.width as usize) * 3) / 4;
    let mut interior_distinct = false;
    for y in y0..y1 {
        let row = &pixels[y * row_bytes..(y + 1) * row_bytes];
        for x in x0..x1 {
            if &row[x * bpp..(x + 1) * bpp] != first {
                interior_distinct = true;
                break;
            }
        }
        if interior_distinct {
            break;
        }
    }
    assert!(
        interior_distinct,
        "{context}: decoded PNG interior plot region is blank"
    );
}

fn assert_non_blank_rgba(img: &RgbaImage, context: &str) {
    assert!(img.width > 0 && img.height > 0, "{context}: empty image");
    assert_eq!(
        img.pixels.len(),
        (img.width as usize) * (img.height as usize) * 4,
        "{context}: RGBA byte length mismatch"
    );
    let first = &img.pixels[0..4];
    let distinct = img
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .any(|px| px.as_slice() != first);
    assert!(distinct, "{context}: rendered image is completely uniform");
}

fn all_24_markers() -> [MarkerShape; 24] {
    [
        MarkerShape::Circle,
        MarkerShape::Square,
        MarkerShape::TriangleUp,
        MarkerShape::TriangleDown,
        MarkerShape::Diamond,
        MarkerShape::Plus,
        MarkerShape::Cross,
        MarkerShape::Star,
        MarkerShape::Hexagon,
        MarkerShape::HalfCircleLeft,
        MarkerShape::HLine,
        MarkerShape::VLine,
        MarkerShape::XFilled,
        MarkerShape::PlusFilled,
        MarkerShape::TriangleRight,
        MarkerShape::TriangleLeft,
        MarkerShape::Pentagon,
        MarkerShape::Point,
        MarkerShape::Pixel,
        MarkerShape::TriDown,
        MarkerShape::TriUp,
        MarkerShape::TriLeft,
        MarkerShape::TriRight,
        MarkerShape::Octagon,
    ]
}

#[test]
fn cpu_direct_and_tessellate_cover_all_markers_and_dense_stamps() {
    let mut fig = FigureSpec::subplots(1, 2);

    // Panel 0: all 24 markers (both stroked and filled+edged) for cpu_direct + tessellate markers.
    for (i, &shape) in all_24_markers().iter().enumerate() {
        let x0 = (i % 6) as f64;
        let y0 = (i / 6) as f64;
        fig.add_scatter(0, vec![x0, x0 + 0.35], vec![y0, y0 + 0.25], None)
            .unwrap();
        if let Some(SeriesSpec::Scatter {
            marker,
            edgecolor,
            edgewidth,
            alpha,
            sizes,
            ..
        }) = fig.axes_mut(0).unwrap().series.last_mut()
        {
            *marker = shape;
            *edgecolor = if i % 2 == 0 { Some(Color::BLACK) } else { None };
            *edgewidth = 0.8;
            *alpha = if i % 3 == 0 { 0.7 } else { 1.0 };
            *sizes = vec![36.0];
        }
    }

    // Panel 1: dense circle scatter (hits CPU direct circle stamp blitter & WGPU marker instancing).
    let n = 3_500usize;
    let xs: Vec<f64> = (0..n).map(|i| i as f64 / n as f64).collect();
    let ys: Vec<f64> = (0..n)
        .map(|i| 0.5 + 0.45 * ((i as f64) * 0.09).sin())
        .collect();
    let cs: Vec<f64> = (0..n).map(|i| i as f64 / n as f64).collect();
    fig.add_scatter(1, xs, ys, Some("Dense")).unwrap();
    if let Some(SeriesSpec::Scatter {
        sizes,
        alpha,
        edgecolor,
        edgewidth,
        c_values,
        colormap,
        ..
    }) = fig.axes_mut(1).unwrap().series.last_mut()
    {
        *sizes = vec![12.0];
        *alpha = 0.65;
        *edgecolor = None;
        *edgewidth = 0.0;
        *c_values = Some(cs);
        *colormap = Some("Viridis".to_string());
    }

    let layout = solve_layout(&fig).unwrap();
    assert!(can_render_direct_cpu(&fig, &layout));
    let img = render_rgba_cpu_direct(&fig, &layout, 72.0).unwrap();
    assert_non_blank_rgba(&img, "cpu_direct all markers + dense stamps");

    #[cfg(feature = "wgpu")]
    {
        let cache = SceneCache::build_with_options(&fig, &layout, &RenderOptions::quality(72.0))
            .expect("SceneCache quality build should succeed");
        assert!(!cache.items.is_empty());
        let fast = SceneCache::build_with_options(&fig, &layout, &RenderOptions::fast(72.0))
            .expect("SceneCache fast build should succeed");
        assert!(!fast.items.is_empty());
    }
}

#[test]
fn cpu_direct_and_tessellate_cover_geo_series_contours_quadmesh_and_rasters() {
    let mut fig = FigureSpec::subplots(2, 2);

    // Panel 0: Geo Robinson with lines, scatter, filled+line contours, quiver, and GeoRaster.
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::geo(GeoProjection::Robinson);
        ax.set_title("Geo Full");
        let lons: Vec<f64> = vec![-60.0, -30.0, 0.0, 30.0, 60.0];
        let lats: Vec<f64> = vec![-30.0, 0.0, 30.0, 60.0];
        let mut z = Vec::new();
        for &la in &lats {
            for &lo in &lons {
                z.push((lo * 0.05).sin() + (la * 0.04).cos());
            }
        }
        ax.series.push(SeriesSpec::Contour {
            x: lons.clone(),
            y: lats.clone(),
            z: z.clone(),
            nrows: lats.len(),
            ncols: lons.len(),
            levels: vec![-1.0, -0.3, 0.3, 1.0, 1.5],
            filled: true,
            extend: ColorbarExtend::Both,
            colormap: "Viridis".to_string(),
            vmin: Some(-1.5),
            vmax: Some(2.0),
            linewidth: 0.8,
            linewidths: None,
            linestyles: None,
            alpha: 0.75,
            label: Some("GeoCF".to_string()),
            zorder: 1,
        });
        ax.series.push(SeriesSpec::Contour {
            x: lons,
            y: lats,
            z,
            nrows: 4,
            ncols: 5,
            levels: vec![-0.5, 0.2, 0.9],
            filled: false,
            extend: ColorbarExtend::Neither,
            colormap: "Plasma".to_string(),
            vmin: None,
            vmax: None,
            linewidth: 1.0,
            linewidths: None,
            linestyles: Some(vec![LineStyle::Solid, LineStyle::Dashed, LineStyle::Dotted]),
            alpha: 0.9,
            label: None,
            zorder: 2,
        });
        ax.series.push(SeriesSpec::Quiver {
            x: vec![-40.0, 0.0, 40.0],
            y: vec![-15.0, 15.0, 35.0],
            u: vec![10.0, -8.0, 12.0],
            v: vec![6.0, 9.0, -5.0],
            color: Color::from_hex("#111827").unwrap(),
            scale: None,
            linewidth: 1.0,
            head_length: 5.0,
            head_width: 3.5,
            alpha: 0.9,
            label: None,
            zorder: 3,
        });
        ax.series.push(SeriesSpec::GeoRaster {
            values: vec![
                0.1,
                0.5,
                0.9,
                f64::NAN,
                0.2,
                0.6,
                0.8,
                0.4,
                0.3,
                0.7,
                0.5,
                0.9,
            ],
            rgba: None,
            nrows: 3,
            ncols: 4,
            x_bounds: (-0.6, 0.6),
            y_bounds: (-0.3, 0.3),
            colormap: "Inferno".to_string(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            interpolation: Interpolation::Nearest,
            alpha: 0.6,
            label: None,
            zorder: 0,
            source_crs: None,
            affine: None,
        });
    }
    fig.add_line(
        0,
        vec![-120.0, -60.0, 0.0, 60.0, 120.0],
        vec![-20.0, 10.0, 35.0, 15.0, -10.0],
        Some("Track"),
    )
    .unwrap();
    fig.add_scatter(0, vec![-74.0, 0.0, 139.7], vec![40.7, 51.5, 35.7], None)
        .unwrap();

    // Panel 1: Geo Orthographic with GeoMesh cells.
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.projection = AxesProjection::geo(GeoProjection::Orthographic {
            center_lon: 10.0,
            center_lat: 30.0,
        });
        ax.set_title("Geo Ortho");
        ax.series.push(SeriesSpec::GeoMesh {
            lons: vec![-10.0, 20.0, 20.0, -10.0, 20.0, 50.0, 50.0, 20.0],
            lats: vec![10.0, 10.0, 35.0, 35.0, 15.0, 15.0, 40.0, 40.0],
            cell_offsets: vec![0, 4, 8],
            values: vec![0.25, 0.85],
            colormap: "Viridis".to_string(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            alpha: 0.8,
            edgecolor: Some(Color::WHITE),
            linewidth: Some(0.7),
            label: None,
            zorder: 2,
        });
    }

    // Panel 2: Cartesian rectilinear + curvilinear QuadMesh with edges + Image + StreamPlot + Barbs.
    {
        let ax = fig.axes_mut(2).unwrap();
        ax.set_title("QuadMesh & Fields");
        ax.series.push(SeriesSpec::QuadMesh {
            x_edges: vec![0.0, 1.0, 2.0, 3.0],
            y_edges: vec![0.0, 1.0, 2.0],
            z: vec![0.1, 0.4, 0.8, 0.3, f64::NAN, 0.9],
            nrows: 2,
            ncols: 3,
            colormap: "Cividis".to_string(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            alpha: 0.85,
            edgecolor: Some(Color::BLACK),
            linewidth: Some(0.5),
            label: Some("RectQM".to_string()),
            zorder: 1,
        });
        ax.series.push(SeriesSpec::Barbs {
            x: vec![0.5, 1.5, 2.5],
            y: vec![0.5, 1.2, 1.6],
            u: vec![5.0, 25.0, 55.0],
            v: vec![10.0, -15.0, 20.0],
            color: Color::BLACK,
            length_pt: 7.0,
            linewidth: 0.9,
            alpha: 0.9,
            label: None,
            zorder: 3,
            increments: None,
            flip_barb: None,
            c_values: Some(vec![10.0, 30.0, 60.0]),
            colormap: Some("Plasma".to_string()),
            vmin: Some(0.0),
            vmax: Some(70.0),
        });
    }

    // Panel 3: Curvilinear 2D QuadMesh + Stem + HexBin + Step line.
    {
        let ax = fig.axes_mut(3).unwrap();
        ax.set_title("Curvilinear & Stats");
        // 2x2 cells => 3x3 = 9 vertices
        ax.series.push(SeriesSpec::QuadMesh {
            x_edges: vec![0.0, 1.1, 2.0, 0.2, 1.3, 2.2, 0.1, 1.2, 2.4],
            y_edges: vec![0.0, 0.1, 0.0, 1.0, 1.2, 1.1, 2.1, 2.0, 2.2],
            z: vec![1.0, 2.0, 3.0, 4.0],
            nrows: 2,
            ncols: 2,
            colormap: "Plasma".to_string(),
            vmin: Some(0.0),
            vmax: Some(5.0),
            alpha: 0.75,
            edgecolor: Some(Color::WHITE),
            linewidth: Some(0.6),
            label: None,
            zorder: 1,
        });
        ax.series.push(SeriesSpec::Stem {
            x: vec![0.3, 0.9, 1.5, 2.1],
            y: vec![0.4, 1.6, 0.9, 1.8],
            baseline: 0.0,
            line_color: Color::from_hex("#2563eb").unwrap(),
            marker_color: Color::from_hex("#dc2626").unwrap(),
            linewidth: 1.0,
            markersize: 5.0,
            alpha: 0.9,
            label: Some("Stems".to_string()),
            zorder: 2,
        });
        ax.series.push(SeriesSpec::HexBin {
            x: vec![0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 0.6, 1.2, 1.8, 0.9],
            y: vec![0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 1.1, 0.7, 1.3, 1.6],
            gridsize: 6,
            colormap: "Magma".to_string(),
            vmin: None,
            vmax: None,
            norm: ColorNorm::Linear,
            alpha: 0.6,
            label: None,
            zorder: 0,
        });
    }
    fig.add_line(3, vec![0.0, 1.0, 2.0], vec![0.5, 1.5, 1.0], Some("Steps"))
        .unwrap();
    if let Some(SeriesSpec::Line {
        step,
        linestyle,
        dash_pattern,
        dash_offset,
        ..
    }) = fig.axes_mut(3).unwrap().series.last_mut()
    {
        *step = StepMode::Mid;
        *linestyle = LineStyle::Dashed;
        *dash_pattern = Some(vec![3.0, 1.5]);
        *dash_offset = Some(0.5);
    }

    let layout = solve_layout(&fig).unwrap();
    assert_eq!(layout.axes.len(), 4);
    let img = render_rgba_cpu(&fig, 72.0).unwrap();
    assert_non_blank_rgba(&img, "cpu geo + quadmesh + fields");

    #[cfg(feature = "wgpu")]
    {
        let cache = SceneCache::build_with_options(&fig, &layout, &RenderOptions::quality(72.0))
            .expect("SceneCache geo + quadmesh build should succeed");
        assert!(!cache.items.is_empty());
    }
}

#[test]
fn cpu_direct_and_tessellate_cover_polar_and_all_colorbar_variants() {
    let mut fig = FigureSpec::subplots(2, 2);

    // Panel 0: Full annular polar with line, scatter, bar, and quiver.
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::Polar;
        ax.set_title("Polar Annular");
        ax.config.polar = PolarConfig {
            r0: Some(-0.5),
            theta0_deg: 90.0,
            theta_dir: -1.0,
            ..PolarConfig::default()
        };
        ax.series.push(SeriesSpec::Quiver {
            x: vec![0.0, 1.5, 3.0, 4.5],
            y: vec![0.5, 0.7, 0.6, 0.8],
            u: vec![0.2, -0.15, 0.1, 0.25],
            v: vec![0.1, 0.2, -0.1, 0.15],
            color: Color::from_hex("#1d4ed8").unwrap(),
            scale: None,
            linewidth: 1.0,
            head_length: 5.0,
            head_width: 3.5,
            alpha: 0.85,
            label: None,
            zorder: 3,
        });
    }
    fig.add_line(
        0,
        vec![0.0, 1.2, 2.5, 4.0, 5.5],
        vec![0.4, 0.9, 0.6, 1.0, 0.5],
        Some("PL"),
    )
    .unwrap();
    fig.add_bar(
        0,
        vec![0.5, 2.0, 3.5, 5.0],
        vec![0.6, 0.8, 0.5, 0.9],
        0.4,
        Some("PB"),
    )
    .unwrap();

    // Panel 1: Sector polar with log radial scale.
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.projection = AxesProjection::Polar;
        ax.set_title("Polar Sector Log");
        ax.config.polar = PolarConfig {
            thetalim: Some((0.0, 180.0)),
            r_scale_log: true,
            ..PolarConfig::default()
        };
    }
    fig.add_scatter(
        1,
        vec![0.3, 1.1, 2.0, 2.8],
        vec![1.0, 10.0, 50.0, 100.0],
        None,
    )
    .unwrap();

    // Panels 2 & 3: Cartesian + colorbars on all 4 sides with all norms/extends/tick_dirs.
    fig.add_line(2, vec![1.0, 2.0, 3.0], vec![1.0, 4.0, 9.0], Some("A"))
        .unwrap();
    fig.add_line(3, vec![1.0, 2.0, 3.0], vec![2.0, 5.0, 3.0], Some("B"))
        .unwrap();
    fig.axes_mut(2).unwrap().config.yscale = ScaleKind::Log { base: 10.0 };
    fig.add_legend(
        GuideTarget::Axes(2),
        LegendLocation::UpperLeft,
        None,
        Some("Leg"),
    );

    for (idx, side, tick_dir, extend, extend_rect, norm, inset) in [
        (
            2,
            Side::Right,
            TickDirection::Out,
            ColorbarExtend::Both,
            false,
            ColorNorm::Linear,
            None,
        ),
        (
            2,
            Side::Left,
            TickDirection::In,
            ColorbarExtend::Min,
            true,
            ColorNorm::Log,
            None,
        ),
        (
            3,
            Side::Bottom,
            TickDirection::InOut,
            ColorbarExtend::Max,
            false,
            ColorNorm::Boundary(vec![1.0, 3.0, 6.0, 10.0]),
            None,
        ),
        (
            3,
            Side::Top,
            TickDirection::Out,
            ColorbarExtend::Both,
            true,
            ColorNorm::TwoSlope { vcenter: 4.0 },
            Some(ColorbarInset {
                loc: ColorbarInsetLoc::UpperRight,
                length_frac: Some(0.45),
                frameon: true,
                framealpha: 0.9,
            }),
        ),
    ] {
        fig.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Axes(idx),
            side,
            colormap: "Viridis".to_string(),
            vmin: 1.0,
            vmax: 10.0,
            label: Some(format!("Scale {idx}")),
            ticks: None,
            width_pt: Some(10.0),
            pad_pt: Some(5.0),
            extend,
            inset,
            norm: Some(norm),
            length_frac: Some(0.85),
            draw_edges: true,
            reverse: idx == 2,
            tick_loc: Some(side),
            locator: None,
            formatter: None,
            align: GuideAlign::Center,
            tick_len_pt: Some(4.0),
            tick_dir: Some(tick_dir),
            minor_ticks: true,
            label_loc: Some(side),
            label_weight: Some(FontWeight::Bold),
            label_rotation: None,
            extend_size_pt: Some(7.0),
            extend_rect,
            label_size: Some(8.5),
            tick_label_size: Some(7.0),
            id: None,
        });
    }

    let layout = solve_layout(&fig).unwrap();
    let img = render_rgba_cpu_direct(&fig, &layout, 72.0).unwrap();
    assert_non_blank_rgba(&img, "cpu_direct polar + all colorbars");

    let png = render_png_cpu(&fig, 72.0).unwrap();
    assert_decoded_png_non_blank(
        &png,
        img.width,
        img.height,
        "render_png_cpu polar + colorbars",
    );

    let _cpu_backend = CpuRasterBackend;
    let auto_img = render_rgba_auto_with_options(&fig, &RenderOptions::fast(72.0)).unwrap();
    assert_non_blank_rgba(&auto_img, "render_rgba_auto_with_options");

    assert!(is_gpu_unavailable_error(&WgpuError::NoAdapter));
    assert!(is_gpu_unavailable_error(&WgpuError::Device(
        "request_device failed: mock".to_string()
    )));
    assert!(!is_gpu_unavailable_error(&WgpuError::Encoding(
        "png error".to_string()
    )));

    #[cfg(feature = "wgpu")]
    {
        let cache = SceneCache::build_with_options(&fig, &layout, &RenderOptions::quality(72.0))
            .expect("SceneCache polar + colorbars build should succeed");
        assert!(!cache.items.is_empty());
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn retained_scene3d_benchmark_handles_invalid_dpi_and_executes_when_gpu_available() {
    let mut fig = FigureSpec::subplots(1, 1);
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::ThreeD(Camera3D::default());
        ax.set_title("3D Bench");
        ax.series.push(SeriesSpec::Surface3D {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.0, 1.0, 2.0],
            z: vec![0.0, 0.5, 0.2, 0.4, 1.0, 0.6, 0.1, 0.7, 0.3],
            nrows: 3,
            ncols: 3,
            colormap: "Viridis".to_string(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            wireframe: false,
            alpha: 0.9,
            label: Some("Surf".to_string()),
            vertex_colors: None,
        });
    }
    let layout = solve_layout(&fig).unwrap();
    // Always verify CPU fallback rendering works regardless of GPU availability.
    let cpu_img = render_rgba_cpu(&fig, 72.0).unwrap();
    assert_non_blank_rgba(&cpu_img, "3D surface cpu fallback");

    let retained = match RetainedGpuScene::build(&fig, &layout, &RenderOptions::quality(72.0)) {
        Ok(r) => r,
        Err(e) if is_gpu_unavailable_error(&e) => return,
        Err(e) => panic!("unexpected RetainedGpuScene::build error: {e:?}"),
    };
    let err = retained
        .benchmark_scene3d_gpu_pass_ms(&fig, 0.0, false)
        .expect_err("zero dpi must error");
    assert!(matches!(err, WgpuError::Device(_)));

    for msaa in [false, true] {
        match retained.benchmark_scene3d_gpu_pass_ms(&fig, 72.0, msaa) {
            Ok(ms) => assert!(ms.is_finite() && ms >= 0.0),
            Err(e) if is_gpu_unavailable_error(&e) => return,
            Err(e) => panic!("unexpected 3D benchmark error (msaa={msaa}): {e:?}"),
        }
    }
}
