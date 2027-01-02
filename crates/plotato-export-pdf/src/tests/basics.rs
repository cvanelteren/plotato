use super::*;

#[test]
fn single_line_plot_produces_valid_pdf_header_and_trailer() {
    let mut fig = FigureSpec::subplots(1, 1).with_suptitle("Line Check");
    fig.add_line(
        0,
        vec![0.0, 1.0, 2.0, f64::NAN, 3.0, 4.0],
        vec![0.5, 1.5, 1.0, f64::NAN, 2.2, 3.1],
        Some("Signal"),
    )
    .unwrap();
    if let Some(ax) = fig.axes_mut(0) {
        ax.set_title("Sub").set_xlabel("X (s)").set_ylabel("Y (mV)");
        ax.config.grid_x = Some(true);
        ax.config.grid_y = Some(true);
    }
    fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperLeft, None, None);

    let pdf = render_pdf(&fig).expect("render_pdf should succeed");
    assert!(
        pdf.len() > 200,
        "PDF output unexpectedly small: {}",
        pdf.len()
    );
    assert!(pdf.starts_with(b"%PDF-"), "missing %PDF- header");
    let tail = String::from_utf8_lossy(&pdf[pdf.len().saturating_sub(64)..]);
    assert!(tail.contains("%%EOF"), "missing %%EOF trailer in: {tail:?}");
}

#[test]
fn uncompressed_fast_pdf_mode_produces_valid_pdf_with_matching_page_count() {
    let mut fig = FigureSpec::subplots(1, 1).with_suptitle("Fast PDF Check");
    let xs: Vec<f64> = (0..500).map(|i| i as f64 * 0.02).collect();
    let ys: Vec<f64> = xs.iter().map(|&x| x.sin()).collect();
    fig.add_line(0, xs, ys, Some("Wave")).unwrap();

    let pdf_compressed = render_pdf_with_compression(&fig, true).unwrap();
    let pdf_uncompressed = render_pdf_with_compression(&fig, false).unwrap();

    assert!(pdf_compressed.starts_with(b"%PDF-"));
    assert!(pdf_uncompressed.starts_with(b"%PDF-"));
    let tail_u =
        String::from_utf8_lossy(&pdf_uncompressed[pdf_uncompressed.len().saturating_sub(64)..]);
    assert!(
        tail_u.contains("%%EOF"),
        "missing %%EOF trailer in uncompressed PDF: {tail_u:?}"
    );
    // Both are single-page PDFs with matching `/Count 1`
    let c_str = String::from_utf8_lossy(&pdf_compressed);
    let u_str = String::from_utf8_lossy(&pdf_uncompressed);
    assert!(c_str.contains("/Count 1"));
    assert!(u_str.contains("/Count 1"));
    assert!(
        pdf_uncompressed.len() > pdf_compressed.len(),
        "uncompressed PDF ({}) should be larger than compressed PDF ({})",
        pdf_uncompressed.len(),
        pdf_compressed.len()
    );
}

#[test]
fn dense_100k_line_pdf_compression_modes() {
    let mut fig = FigureSpec::subplots(1, 1);
    let n = 100_000usize;
    let xs: Vec<f64> = (0..n).map(|i| i as f64 * 0.0001).collect();
    let ys: Vec<f64> = xs
        .iter()
        .map(|&x| (x * 4.0).sin() + 0.25 * (x * 23.0).cos())
        .collect();
    fig.add_line(0, xs, ys, None).unwrap();
    fig.axes_mut(0).unwrap().set_title("100k PDF");

    // Warmup
    let _ = render_pdf_with_compression(&fig, true).unwrap();
    let _ = render_pdf_with_compression(&fig, false).unwrap();

    let mut t_comp = Vec::with_capacity(3);
    let mut len_comp = 0usize;
    for _ in 0..3 {
        let t0 = std::time::Instant::now();
        let b = render_pdf_with_compression(&fig, true).unwrap();
        t_comp.push(t0.elapsed().as_secs_f64() * 1000.0);
        len_comp = b.len();
        assert!(b.starts_with(b"%PDF-"));
    }
    let mut t_raw = Vec::with_capacity(3);
    let mut len_raw = 0usize;
    for _ in 0..3 {
        let t0 = std::time::Instant::now();
        let b = render_pdf_with_compression(&fig, false).unwrap();
        t_raw.push(t0.elapsed().as_secs_f64() * 1000.0);
        len_raw = b.len();
        assert!(b.starts_with(b"%PDF-"));
    }
    t_comp.sort_by(f64::total_cmp);
    t_raw.sort_by(f64::total_cmp);
    eprintln!(
        "[pdf-100k] compress=true: median={:.2}ms ({len_comp} bytes) | compress=false: median={:.2}ms ({len_raw} bytes)",
        t_comp[1], t_raw[1]
    );
    assert!(len_raw > len_comp);
}

#[test]
#[ignore]
fn bench_wave2_100k_pdf_deflate() {
    let mut fig = FigureSpec::subplots(1, 1);
    let n = 100_000usize;
    let xs: Vec<f64> = (0..n).map(|i| i as f64 * 0.0001).collect();
    let ys: Vec<f64> = xs
        .iter()
        .map(|&x| (x * 4.0).sin() + 0.25 * (x * 23.0).cos())
        .collect();
    fig.add_line(0, xs, ys, None).unwrap();
    fig.axes_mut(0).unwrap().set_title("100k PDF");

    // Warmup
    let _ = render_pdf_with_compression(&fig, true).unwrap();

    let runs = 7usize;
    let mut t_comp = Vec::with_capacity(runs);
    let mut last_bytes = Vec::new();
    for _ in 0..runs {
        let t0 = std::time::Instant::now();
        let b = render_pdf_with_compression(&fig, true).unwrap();
        t_comp.push(t0.elapsed().as_secs_f64() * 1000.0);
        last_bytes = b;
    }
    t_comp.sort_by(f64::total_cmp);
    if let Ok(out_path) = std::env::var("PLOTATO_BENCH_PDF_OUT") {
        std::fs::write(&out_path, &last_bytes).unwrap();
    }
    eprintln!(
        "[BENCH pdf_100k compress=true] median={:.2}ms | min={:.2}ms | bytes={}",
        t_comp[runs / 2],
        t_comp[0],
        last_bytes.len()
    );
}

#[test]
fn multi_subplot_scientific_figure_with_3d_renders_cleanly() {
    let mut fig = FigureSpec::subplots(2, 3)
        .with_suptitle("Multi-Modal Scientific Benchmark")
        .with_abc(AbcConfig::default());

    // Subplot 0: Lines (step + dashes + markers) + Scatter with colormap
    if let Some(ax) = fig.axes_mut(0) {
        ax.set_title("Lines & Scatter")
            .set_xlabel("Time (s)")
            .set_ylabel("Amplitude");
        ax.add_series(SeriesSpec::Line {
            x: vec![0.0, 1.0, 2.0, 3.0, 4.0],
            y: vec![1.0, 2.4, 1.8, 3.2, 2.9],
            label: Some("Step Dashed".to_string()),
            color: Color::from_hex("#2b5b84").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Dashed,
            marker: MarkerShape::TriangleUp,
            markersize: 4.5,
            alpha: 0.9,
            step: StepMode::Post,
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
            x: vec![0.5, 1.5, 2.5, 3.5],
            y: vec![1.2, 2.0, 2.7, 3.0],
            sizes: vec![20.0, 36.0, 49.0, 25.0],
            color: Color::from_hex("#c85a32").unwrap(),
            c_values: Some(vec![0.1, 0.4, 0.7, 1.0]),
            colormap: Some("Viridis".to_string()),
            vmin: Some(0.0),
            vmax: Some(1.0),
            marker: MarkerShape::Circle,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.95,
            label: Some("Samples".to_string()),
            zorder: 3,
            source_len: None,
            source_indices: None,
        });
        ax.add_annotation(AnnotationSpec {
            text: "Peak".to_string(),
            x: 0.5,
            y: 0.85,
            color: None,
            font_size: None,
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
    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::UpperLeft,
        None,
        Some("Series"),
    );

    let theme = fig.theme.clone();
    // Subplot 1: Bars + FillBetween + ErrorBar
    if let Some(ax) = fig.axes_mut(1) {
        ax.set_title("Bars & Error");
        ax.add_bar(
            vec![0.0, 1.0, 2.0],
            vec![3.2, 4.5, 2.8],
            0.5,
            Some("Mean"),
            &theme,
        );
        ax.add_series(SeriesSpec::ErrorBar {
            x: vec![0.0, 1.0, 2.0],
            y: vec![3.2, 4.5, 2.8],
            xerr: None,
            yerr: Some(vec![0.4, 0.6, 0.3]),
            color: Color::BLACK,
            linewidth: 1.0,
            capsize: 3.0,
            xerr_low: None,
            yerr_low: None,
            ecolor: None,
            elinewidth: None,
            capthick: None,
            marker: MarkerShape::Diamond,
            markersize: 3.5,
            alpha: 1.0,
            label: None,
            zorder: 4,
        });
    }

    // Subplot 2: Heatmap (Image) + Colorbar
    if let Some(ax) = fig.axes_mut(2) {
        ax.set_title("Heatmap");
        let mut data = Vec::with_capacity(16);
        for r in 0..4 {
            for c in 0..4 {
                data.push((r * 4 + c) as f64);
            }
        }
        ax.add_series(SeriesSpec::Image {
            data,
            nrows: 4,
            ncols: 4,
            extent: Some([0.0, 4.0, 0.0, 4.0]),
            colormap: "Fire".to_string(),
            vmin: Some(0.0),
            vmax: Some(15.0),
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
    }
    fig.add_colorbar(
        GuideTarget::Axes(2),
        Side::Right,
        "Fire",
        0.0,
        15.0,
        Some("Intensity"),
    );

    // Subplot 3: Histogram + FillBetween
    if let Some(ax) = fig.axes_mut(3) {
        ax.set_title("Distribution")
            .set_xlabel("Value")
            .set_ylabel("Count");
        ax.add_histogram(
            vec![0.2, 0.5, 0.7, 1.1, 1.2, 1.4, 1.8, 2.1, 2.3, 2.8],
            5,
            Some("Hist"),
            &theme,
        );
        ax.add_fill_between(
            vec![0.0, 1.0, 2.0, 3.0],
            vec![0.5, 1.2, 1.5, 0.4],
            vec![0.0, 0.2, 0.3, 0.0],
            Some("Band"),
            &theme,
        );
    }

    // Subplot 4: BoxPlot + ViolinPlot
    if let Some(ax) = fig.axes_mut(4) {
        ax.set_title("Box & Violin");
        ax.add_series(SeriesSpec::ViolinPlot {
            groups: vec![ViolinGroupData {
                label: Some("A".to_string()),
                values: vec![1.0, 1.5, 1.7, 2.0, 2.1, 2.4, 3.0],
            }],
            positions: vec![0.0],
            width: 0.6,
            horizontal: false,
            side: plotato_core::ViolinSide::Both,
            show_box: true,
            show_median: true,
            color: Color::from_hex("#2a7b76").unwrap(),
            edgecolor: Color::from_hex("#22252A").unwrap(),
            alpha: 0.7,
            label: None,
            zorder: 1,
        });
        ax.add_series(SeriesSpec::BoxPlot {
            groups: vec![BoxGroupData {
                label: Some("B".to_string()),
                values: vec![1.2, 1.8, 2.0, 2.3, 2.6, 4.5],
            }],
            positions: vec![1.0],
            width: 0.5,
            horizontal: false,
            show_fliers: true,
            show_means: true,
            color: Color::from_hex("#d4a03c").unwrap(),
            edgecolor: Color::from_hex("#22252A").unwrap(),
            alpha: 0.85,
            label: None,
            hatch: HatchPattern::None,
            zorder: 2,
        });
    }

    // Subplot 5: 3D Surface + Line3D
    if let Some(ax) = fig.axes_mut(5) {
        ax.projection = AxesProjection::ThreeD(Camera3D::default());
        ax.set_title("3D Surface").set_xlabel("X").set_ylabel("Y");
        ax.config.zlabel = Some("Z".to_string());
        let nx = 10usize;
        let ny = 10usize;
        let xs: Vec<f64> = (0..nx)
            .map(|i| -1.0 + 2.0 * i as f64 / (nx - 1) as f64)
            .collect();
        let ys: Vec<f64> = (0..ny)
            .map(|j| -1.0 + 2.0 * j as f64 / (ny - 1) as f64)
            .collect();
        let mut zs = Vec::with_capacity(nx * ny);
        for &y in &ys {
            for &x in &xs {
                zs.push((x * x + y * y).cos());
            }
        }
        ax.add_series(SeriesSpec::Surface3D {
            x: xs,
            y: ys,
            z: zs,
            nrows: ny,
            ncols: nx,
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            wireframe: true,
            alpha: 0.95,
            label: None,
            vertex_colors: None,
        });
        ax.add_series(SeriesSpec::Line3D {
            x: vec![-1.0, 0.0, 1.0],
            y: vec![-1.0, 0.0, 1.0],
            z: vec![0.0, 1.1, 0.0],
            color: Color::from_hex("#c85a32").unwrap(),
            linewidth: 1.8,
            alpha: 1.0,
            label: None,
            linestyle: plotato_style::LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
        });
    }

    let pdf = render_pdf(&fig).expect("complex multi-subplot PDF should render");
    assert!(pdf.starts_with(b"%PDF-"));
    assert!(pdf.len() > 2000);
}

#[test]
fn quadmesh_contour_quiver_and_log_scale_render_cleanly() {
    let mut fig = FigureSpec::subplots(1, 2);

    if let Some(ax) = fig.axes_mut(0) {
        ax.set_title("Contour & Quiver");
        let xs: Vec<f64> = vec![0.0, 1.0, 2.0, 3.0];
        let ys: Vec<f64> = vec![0.0, 1.0, 2.0, 3.0];
        let mut zs = Vec::with_capacity(16);
        for &y in &ys {
            for &x in &xs {
                zs.push((x - 1.5_f64).powi(2) + (y - 1.5_f64).powi(2));
            }
        }
        ax.add_series(SeriesSpec::Contour {
            x: xs.clone(),
            y: ys.clone(),
            z: zs.clone(),
            nrows: 4,
            ncols: 4,
            levels: vec![0.5, 1.5, 2.5, 3.5],
            filled: true,
            extend: plotato_core::ColorbarExtend::Neither,
            colormap: "Ice".to_string(),
            vmin: Some(0.0),
            vmax: Some(4.5),
            linewidth: 0.8,
            linewidths: None,
            linestyles: None,
            alpha: 0.85,
            label: None,
            zorder: 1,
        });
        ax.add_series(SeriesSpec::Contour {
            x: xs,
            y: ys,
            z: zs,
            nrows: 4,
            ncols: 4,
            levels: vec![1.0, 2.0, 3.0],
            filled: false,
            extend: plotato_core::ColorbarExtend::Neither,
            colormap: "Greys".to_string(),
            vmin: Some(0.0),
            vmax: Some(4.5),
            linewidth: 0.8,
            linewidths: None,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder: 2,
        });
        ax.add_series(SeriesSpec::Quiver {
            x: vec![0.5, 1.5, 2.5],
            y: vec![0.5, 1.5, 2.5],
            u: vec![0.4, -0.3, 0.2],
            v: vec![0.3, 0.5, -0.4],
            color: Color::BLACK,
            scale: None,
            linewidth: 1.0,
            head_length: 3.0,
            head_width: 2.0,
            alpha: 1.0,
            label: None,
            zorder: 3,
        });
    }

    if let Some(ax) = fig.axes_mut(1) {
        ax.set_title("QuadMesh + Log");
        ax.config.yscale = ScaleKind::Log { base: 10.0 };
        ax.add_series(SeriesSpec::QuadMesh {
            x_edges: vec![0.0, 1.0, 2.0],
            y_edges: vec![1.0, 10.0, 100.0],
            z: vec![0.2, 0.8, 0.5, 0.9],
            nrows: 2,
            ncols: 2,
            colormap: "Plasma".to_string(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            alpha: 1.0,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: 1,
        });
    }

    let pdf = render_pdf(&fig).expect("contour/quiver/quadmesh/log PDF should render");
    assert!(pdf.starts_with(b"%PDF-"));
}

#[test]
fn scatter3d_mesh3d_horizontal_variants_and_outer_guides_render() {
    let mut fig = FigureSpec::subplots(1, 2).with_suptitle("3D Mesh & Horizontal");
    let theme = fig.theme.clone();

    if let Some(ax) = fig.axes_mut(0) {
        ax.set_title("Horizontal + Rotated Ticks")
            .set_xlabel("Magnitude")
            .set_ylabel("Group");
        ax.config.tick_rotation_x = 45.0;
        ax.add_series(SeriesSpec::Bar {
            positions: vec![0.0, 1.0],
            heights: vec![2.5, 4.0],
            bottoms: None,
            width: 0.4,
            horizontal: true,
            color: Color::from_hex("#2b5b84").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.9,
            label: Some("Horiz Bar".to_string()),
            category_labels: None,
            hatch: HatchPattern::None,
            zorder: 1,
        });
        ax.add_series(SeriesSpec::BoxPlot {
            groups: vec![BoxGroupData {
                label: Some("G1".to_string()),
                values: vec![1.0, 2.0, 2.5, 3.0, 3.8],
            }],
            positions: vec![2.0],
            width: 0.4,
            horizontal: true,
            show_fliers: true,
            show_means: true,
            color: Color::from_hex("#7e5a82").unwrap(),
            edgecolor: Color::BLACK,
            alpha: 0.8,
            label: Some("Horiz Box".to_string()),
            hatch: HatchPattern::None,
            zorder: 2,
        });
        ax.add_series(SeriesSpec::Line {
            x: vec![0.5, 1.5, 2.5, 3.5],
            y: vec![0.2, 0.8, 1.4, 2.0],
            label: Some("Markers".to_string()),
            color: theme.cycle.color_at(1),
            linewidth: 1.2,
            linestyle: LineStyle::DashDot,
            marker: MarkerShape::Star,
            markersize: 5.0,
            alpha: 1.0,
            step: StepMode::Mid,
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

    if let Some(ax) = fig.axes_mut(1) {
        ax.projection = AxesProjection::ThreeD(Camera3D::default());
        ax.set_title("Scatter3D & Mesh3D")
            .set_xlabel("X")
            .set_ylabel("Y");
        ax.config.zlabel = Some("Z".to_string());
        ax.add_series(SeriesSpec::Mesh3D {
            vertices: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.5, 1.0, 0.0],
                [0.5, 0.5, 1.0],
            ],
            indices: vec![[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
            vertex_colors: Some(vec![
                Color::from_hex("#2b5b84").unwrap(),
                Color::from_hex("#c85a32").unwrap(),
                Color::from_hex("#2a7b76").unwrap(),
                Color::from_hex("#d4a03c").unwrap(),
            ]),
            face_color: Color::from_hex("#2b5b84").unwrap(),
            alpha: 0.85,
            label: Some("Tetra".to_string()),
        });
        ax.add_series(SeriesSpec::Scatter3D {
            x: vec![0.2, 0.8, 0.5],
            y: vec![0.2, 0.3, 0.9],
            z: vec![0.4, 0.6, 0.8],
            sizes: vec![18.0, 25.0, 32.0],
            color: Color::BLACK,
            c_values: Some(vec![0.0, 0.5, 1.0]),
            colormap: Some("Plasma".to_string()),
            vmin: Some(0.0),
            vmax: Some(1.0),
            alpha: 1.0,
            label: Some("Pts3D".to_string()),
        });
    }

    fig.add_colorbar(
        GuideTarget::Axes(1),
        Side::Bottom,
        "Plasma",
        0.0,
        1.0,
        Some("Scale"),
    );
    fig.add_legend(
        GuideTarget::Figure,
        LegendLocation::OuterTop,
        None,
        Some("All"),
    );

    let layout = solve_layout(&fig).expect("layout should solve");
    let pdf = render_pdf_with_layout(&fig, &layout).expect("render_pdf_with_layout should pass");
    assert!(pdf.starts_with(b"%PDF-"));
    assert!(pdf.len() > 2000);
}

#[test]
fn pdf_backend_trait_renders_valid_pdf() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 3.0, 2.0], Some("Wave"))
        .unwrap();
    let backend = PdfBackend;
    assert_eq!(backend.kind(), BackendKind::Pdf);
    assert_eq!(backend.name(), "pdf");
    let out = backend
        .render(&fig, &RenderOptions::default())
        .expect("PdfBackend::render should succeed");
    match out {
        RenderOutput::Pdf(bytes) => assert_valid_pdf(&bytes),
        other => panic!("expected RenderOutput::Pdf, got {other:?}"),
    }
}

#[test]
fn polar_projection_and_polar_series_produce_valid_pdf() {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};
    let mut fig = FigureSpec::subplots(1, 1);
    if let Some(ax) = fig.axes_mut(0) {
        ax.projection = AxesProjection::Polar;
        ax.set_title("Polar Rose & Bars");
        let n = 64usize;
        let theta: Vec<f64> = (0..=n).map(|i| TAU * i as f64 / n as f64).collect();
        let r: Vec<f64> = theta.iter().map(|&t| 1.0 + 0.5 * (3.0 * t).cos()).collect();
        let r_lo: Vec<f64> = vec![0.2; n + 1];
        ax.add_series(SeriesSpec::FillBetween {
            x: theta.clone(),
            y1: r.clone(),
            y2: r_lo,
            color: Color::from_hex("#2b5b84").unwrap(),
            alpha: 0.25,
            edgecolor: None,
            edgewidth: 0.0,
            label: Some("Band".to_string()),
            hatch: HatchPattern::None,
            zorder: 1,
        });
        ax.add_series(SeriesSpec::Line {
            x: theta,
            y: r,
            label: Some("Rose".to_string()),
            color: Color::from_hex("#2b5b84").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 3.0,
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
        ax.add_series(SeriesSpec::Bar {
            positions: vec![0.4, 1.8, 3.5],
            heights: vec![0.8, 1.2, 0.9],
            bottoms: Some(vec![0.1, 0.1, 0.1]),
            width: 0.35,
            horizontal: false,
            color: Color::from_hex("#c85a32").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.5,
            alpha: 0.75,
            label: Some("Sectors".to_string()),
            category_labels: None,
            hatch: HatchPattern::None,
            zorder: 0,
        });
        ax.add_series(SeriesSpec::Scatter {
            x: vec![0.0, FRAC_PI_2, PI],
            y: vec![1.5, 1.0, 0.5],
            sizes: vec![24.0],
            color: Color::from_hex("#2a7b76").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Diamond,
            edgecolor: Some(Color::WHITE),
            edgewidth: 0.5,
            alpha: 1.0,
            label: None,
            zorder: 3,
            source_len: None,
            source_indices: None,
        });
    }
    let pdf = render_pdf(&fig).expect("polar PDF should render");
    assert_valid_pdf(&pdf);
}

#[test]
fn geo_and_globe3d_projections_produce_valid_pdf() {
    let mut fig = FigureSpec::subplots(1, 2).with_suptitle("Geo & Globe3D");
    if let Some(ax) = fig.axes_mut(0) {
        ax.projection = AxesProjection::Geo {
            projection: plotato_core::GeoProjection::Robinson,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_hex("#dcebf7").unwrap()),
            land_color: Some(Color::from_hex("#e8e2d5").unwrap()),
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
        ax.set_title("Robinson World");
        ax.add_series(SeriesSpec::Line {
            x: vec![-74.0, -0.1, 139.7],
            y: vec![40.7, 51.5, 35.7],
            label: Some("Flight".to_string()),
            color: Color::from_hex("#c85a32").unwrap(),
            linewidth: 1.5,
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
        ax.add_series(SeriesSpec::Scatter {
            x: vec![-74.0, -0.1, 139.7, 151.2],
            y: vec![40.7, 51.5, 35.7, -33.9],
            sizes: vec![25.0],
            color: Color::from_hex("#2b5b84").unwrap(),
            c_values: Some(vec![1.0, 2.0, 3.0, 4.0]),
            colormap: Some("Fire".to_string()),
            vmin: Some(1.0),
            vmax: Some(4.0),
            marker: MarkerShape::Circle,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.5,
            alpha: 0.95,
            label: None,
            zorder: 3,
            source_len: None,
            source_indices: None,
        });
    }
    if let Some(ax) = fig.axes_mut(1) {
        ax.projection = AxesProjection::Globe3D {
            camera: Camera3D {
                elev_deg: 25.0,
                azim_deg: -30.0,
                ..Camera3D::default()
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::from_hex("#2b5b84").unwrap(),
            land_color: Color::from_hex("#7ea870").unwrap(),
            show_borders: false,
            show_rivers: false,
        };
        ax.set_title("3D Globe");
        ax.add_series(SeriesSpec::Line {
            x: vec![-74.0, -0.1, 31.2],
            y: vec![40.7, 51.5, 30.0],
            label: None,
            color: Color::from_hex("#d4a03c").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::Circle,
            markersize: 3.5,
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

    let pdf = render_pdf(&fig).expect("geo & globe3d PDF should render");
    assert_valid_pdf(&pdf);

    // Also verify Orthographic land-fill horizon clipping path
    let mut ortho_fig = FigureSpec::subplots(1, 1);
    ortho_fig.axes[0].projection = AxesProjection::Geo {
        projection: plotato_core::GeoProjection::Orthographic {
            center_lon: -20.0,
            center_lat: 35.0,
        },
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
    let ortho_pdf = render_pdf(&ortho_fig).expect("orthographic geo PDF should render");
    assert_valid_pdf(&ortho_pdf);

    // Verify Globe3D honors camera elev_deg/azim_deg and Scatter overlays
    let mut g1 = FigureSpec::subplots(1, 1);
    g1.axes[0].projection = AxesProjection::Globe3D {
        camera: Camera3D {
            elev_deg: 20.0,
            azim_deg: 10.0,
            ..Camera3D::default()
        },
        show_coastlines: true,
        show_graticules: true,
        ocean_color: Color::from_rgba8(216, 234, 246, 255),
        land_color: Color::from_rgba8(213, 222, 200, 255),
        show_borders: false,
        show_rivers: false,
    };
    g1.axes[0].add_series(SeriesSpec::Scatter {
        x: vec![0.0, 170.0],
        y: vec![20.0, 20.0],
        sizes: vec![25.0],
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
    let g1_pdf = render_pdf(&g1).expect("globe3d view 1 PDF should render");
    assert_valid_pdf(&g1_pdf);

    let mut g2 = g1.clone();
    if let AxesProjection::Globe3D { ref mut camera, .. } = g2.axes[0].projection {
        camera.elev_deg = -40.0;
        camera.azim_deg = -130.0;
    }
    let g2_pdf = render_pdf(&g2).expect("globe3d view 2 PDF should render");
    assert_valid_pdf(&g2_pdf);
    assert_ne!(g1_pdf, g2_pdf);
}

#[test]
fn twin_axes_and_recursive_panels_produce_valid_pdf() {
    use plotato_core::{AxesSpec, GridCell, PanelSpec};

    let mut fig = FigureSpec::subplots(1, 1);
    let theme = fig.theme.clone();
    if let Some(ax) = fig.axes_mut(0) {
        ax.set_title("Twins & Panels")
            .set_xlabel("X")
            .set_ylabel("Left Y");
        ax.add_line(
            vec![0.0, 1.0, 2.0, 3.0],
            vec![1.0, 4.0, 2.0, 5.0],
            Some("Primary"),
            &theme,
        );

        let mut tx = AxesSpec::new(
            101,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        tx.set_ylabel("Right Y ($10^{-3}$)");
        tx.add_series(SeriesSpec::Line {
            x: vec![0.0, 1.0, 2.0, 3.0],
            y: vec![100.0, 250.0, 180.0, 320.0],
            label: Some("TwinX".to_string()),
            color: Color::from_hex("#c85a32").unwrap(),
            linewidth: 1.4,
            linestyle: LineStyle::Dashed,
            marker: MarkerShape::Square,
            markersize: 3.5,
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
        ax.twin_x = Some(Box::new(tx));

        let mut ty = AxesSpec::new(
            102,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        ty.set_xlabel("Top X");
        ty.add_series(SeriesSpec::Line {
            x: vec![10.0, 20.0, 30.0, 40.0],
            y: vec![2.0, 3.5, 3.0, 4.5],
            label: Some("TwinY".to_string()),
            color: Color::from_hex("#2a7b76").unwrap(),
            linewidth: 1.2,
            linestyle: LineStyle::Dotted,
            marker: MarkerShape::None,
            markersize: 3.0,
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
        ax.twin_y = Some(Box::new(ty));

        let mut panel_ax = AxesSpec::new(
            201,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        panel_ax.set_xlabel("Hist");
        panel_ax.add_histogram(vec![1.2, 1.8, 2.3, 3.1, 3.8, 4.2, 4.6], 4, None, &theme);
        ax.panels.push(PanelSpec {
            side: Side::Right,
            width_pt: 36.0,
            pad_pt: 6.0,
            axes: Box::new(panel_ax),
            share: true,
        });

        let mut top_panel = AxesSpec::new(
            202,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        top_panel.add_bar(
            vec![0.0, 1.0, 2.0, 3.0],
            vec![1.0, 2.0, 1.5, 2.5],
            0.6,
            None,
            &theme,
        );
        ax.panels.push(PanelSpec {
            side: Side::Top,
            width_pt: 28.0,
            pad_pt: 6.0,
            axes: Box::new(top_panel),
            share: true,
        });
    }

    let pdf = render_pdf(&fig).expect("twin + panels PDF should render");
    assert_valid_pdf(&pdf);
}

#[test]
fn legend_text_color_overrides_change_pdf_text_ink() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("Alpha"))
        .unwrap();
    fig.add_line(0, vec![0.0, 1.0], vec![1.0, 0.0], Some("Beta"))
        .unwrap();
    fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);
    let base = render_pdf_with_compression(&fig, false).unwrap();
    assert_valid_pdf(&base);
    assert_eq!(base, render_pdf_with_compression(&fig, false).unwrap());

    let theme_ink = fig.theme.label_color;
    let set = |fig: &mut FigureSpec, lc: Option<Color>, tc: Option<Color>| {
        if let Some(plotato_core::GuideSpec::Legend {
            entries,
            label_color,
            ..
        }) = fig.guides.last_mut()
        {
            *label_color = lc;
            entries[0].text_color = tc;
        }
    };
    // Overriding with the theme ink itself is a no-op.
    let mut same = fig.clone();
    set(&mut same, Some(theme_ink), Some(theme_ink));
    assert_eq!(render_pdf_with_compression(&same, false).unwrap(), base);

    let pink = Color::rgba(1.0, 0.0, 0.5, 1.0);
    let mut legend_wide = fig.clone();
    set(&mut legend_wide, Some(pink), None);
    let lw = render_pdf_with_compression(&legend_wide, false).unwrap();
    assert_valid_pdf(&lw);
    assert_ne!(lw, base);

    let mut per_entry = fig.clone();
    set(&mut per_entry, None, Some(pink));
    let pe = render_pdf_with_compression(&per_entry, false).unwrap();
    assert_ne!(pe, base);
    assert_ne!(pe, lw);
}

fn count_pdf_filled_closed_paths(pdf: &[u8]) -> usize {
    let text = String::from_utf8_lossy(pdf);
    let tokens: Vec<&str> = text.split_ascii_whitespace().collect();
    tokens
        .windows(2)
        .filter(|w| w[0] == "h" && matches!(w[1], "f" | "f*" | "B" | "B*"))
        .count()
}

#[test]
fn log_axis_vertical_and_horizontal_bars_emit_filled_rects_in_pdf() {
    let bar_fill = Color::rgba(0.9, 0.2, 0.3, 1.0);

    // 1. Vertical bars on log y-axis (default baseline 0.0 -> plot-box bottom fallback)
    let mut empty_v = FigureSpec::subplots(1, 1);
    empty_v.axes[0].config.yscale = ScaleKind::Log { base: 10.0 };
    empty_v.axes[0].config.xlim = Some((-0.8, 2.8));
    empty_v.axes[0].config.ylim = Some((1.0, 2000.0));
    let empty_v_pdf = render_pdf_with_compression(&empty_v, false).unwrap();
    assert_valid_pdf(&empty_v_pdf);

    let mut fig_v = empty_v.clone();
    fig_v.axes[0].add_series(SeriesSpec::Bar {
        positions: vec![0.0, 1.0, 2.0],
        heights: vec![10.0, 100.0, 1000.0],
        bottoms: None,
        width: 0.6,
        horizontal: false,
        color: bar_fill,
        edgecolor: Some(Color::BLACK),
        edgewidth: 0.6,
        alpha: 1.0,
        label: None,
        category_labels: None,
        hatch: HatchPattern::None,
        zorder: 2,
    });
    let pdf_v = render_pdf_with_compression(&fig_v, false).unwrap();
    assert_valid_pdf(&pdf_v);
    assert_ne!(pdf_v, empty_v_pdf, "log-y vertical bars were dropped");
    let fills_empty_v = count_pdf_filled_closed_paths(&empty_v_pdf);
    let fills_bars_v = count_pdf_filled_closed_paths(&pdf_v);
    assert!(
        fills_bars_v >= fills_empty_v + 3,
        "expected >= 3 extra filled rect paths for 3 vertical log-y bars (empty={fills_empty_v}, bars={fills_bars_v})"
    );

    // Also verify inverted log y-axis and explicit positive stacked bottoms
    let mut fig_v_inv = fig_v.clone();
    fig_v_inv.axes[0].config.invert_y = true;
    let pdf_v_inv = render_pdf_with_compression(&fig_v_inv, false).unwrap();
    assert_valid_pdf(&pdf_v_inv);
    assert_ne!(pdf_v_inv, pdf_v);

    let mut fig_v_stacked = empty_v.clone();
    fig_v_stacked.axes[0].add_series(SeriesSpec::Bar {
        positions: vec![0.0, 1.0, 2.0],
        heights: vec![20.0, 200.0, 500.0],
        bottoms: Some(vec![0.0, 10.0, 100.0]),
        width: 0.6,
        horizontal: false,
        color: bar_fill,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        label: None,
        category_labels: None,
        hatch: HatchPattern::None,
        zorder: 2,
    });
    let pdf_v_stacked = render_pdf_with_compression(&fig_v_stacked, false).unwrap();
    assert_valid_pdf(&pdf_v_stacked);
    let fills_stacked = count_pdf_filled_closed_paths(&pdf_v_stacked);
    assert!(
        fills_stacked >= fills_empty_v + 3,
        "expected all 3 stacked log-y bars (mixed 0.0 and positive bottoms) to emit filled rects (empty={fills_empty_v}, stacked={fills_stacked})"
    );

    // 2. Horizontal bars on log x-axis (default baseline 0.0 -> plot-box left/right fallback)
    let mut empty_h = FigureSpec::subplots(1, 1);
    empty_h.axes[0].config.xscale = ScaleKind::Log { base: 10.0 };
    empty_h.axes[0].config.xlim = Some((1.0, 2000.0));
    empty_h.axes[0].config.ylim = Some((-0.8, 2.8));
    let empty_h_pdf = render_pdf_with_compression(&empty_h, false).unwrap();
    assert_valid_pdf(&empty_h_pdf);

    let mut fig_h = empty_h.clone();
    fig_h.axes[0].add_series(SeriesSpec::Bar {
        positions: vec![0.0, 1.0, 2.0],
        heights: vec![10.0, 100.0, 1000.0],
        bottoms: None,
        width: 0.6,
        horizontal: true,
        color: bar_fill,
        edgecolor: Some(Color::BLACK),
        edgewidth: 0.6,
        alpha: 1.0,
        label: None,
        category_labels: None,
        hatch: HatchPattern::None,
        zorder: 2,
    });
    let pdf_h = render_pdf_with_compression(&fig_h, false).unwrap();
    assert_valid_pdf(&pdf_h);
    assert_ne!(pdf_h, empty_h_pdf, "log-x horizontal bars were dropped");
    let fills_empty_h = count_pdf_filled_closed_paths(&empty_h_pdf);
    let fills_bars_h = count_pdf_filled_closed_paths(&pdf_h);
    assert!(
        fills_bars_h >= fills_empty_h + 3,
        "expected >= 3 extra filled rect paths for 3 horizontal log-x bars (empty={fills_empty_h}, bars={fills_bars_h})"
    );

    let mut fig_h_inv = fig_h.clone();
    fig_h_inv.axes[0].config.invert_x = true;
    let pdf_h_inv = render_pdf_with_compression(&fig_h_inv, false).unwrap();
    assert_valid_pdf(&pdf_h_inv);
    assert_ne!(pdf_h_inv, pdf_h);
}

#[test]
fn log_axis_histogram_emits_filled_bins_in_pdf() {
    let hist_fill = Color::rgba(0.15, 0.55, 0.75, 1.0);
    // 4 non-empty bins spanning [0, 4] with counts 2, 10, 40, 120
    let mut values = Vec::new();
    values.extend(std::iter::repeat_n(0.5, 2));
    values.extend(std::iter::repeat_n(1.5, 10));
    values.extend(std::iter::repeat_n(2.5, 40));
    values.extend(std::iter::repeat_n(3.5, 120));

    // Vertical histogram on log y-axis
    let mut empty_v = FigureSpec::subplots(1, 1);
    empty_v.axes[0].config.yscale = ScaleKind::Log { base: 10.0 };
    empty_v.axes[0].config.xlim = Some((0.0, 4.0));
    empty_v.axes[0].config.ylim = Some((1.0, 200.0));
    let empty_v_pdf = render_pdf_with_compression(&empty_v, false).unwrap();
    assert_valid_pdf(&empty_v_pdf);

    let mut fig_v = empty_v.clone();
    fig_v.axes[0].add_series(SeriesSpec::Histogram {
        values: values.clone(),
        bins: 4,
        range: Some((0.0, 4.0)),
        density: false,
        cumulative: false,
        horizontal: false,
        color: hist_fill,
        edgecolor: Some(Color::BLACK),
        alpha: 1.0,
        label: None,
        hatch: HatchPattern::None,
        zorder: 2,
    });
    let pdf_v = render_pdf_with_compression(&fig_v, false).unwrap();
    assert_valid_pdf(&pdf_v);
    assert_ne!(pdf_v, empty_v_pdf, "log-y histogram bins were dropped");
    let fills_empty_v = count_pdf_filled_closed_paths(&empty_v_pdf);
    let fills_hist_v = count_pdf_filled_closed_paths(&pdf_v);
    assert!(
        fills_hist_v >= fills_empty_v + 4,
        "expected >= 4 extra filled rect paths for 4 vertical log-y histogram bins (empty={fills_empty_v}, hist={fills_hist_v})"
    );

    // Horizontal histogram on log x-axis
    let mut empty_h = FigureSpec::subplots(1, 1);
    empty_h.axes[0].config.xscale = ScaleKind::Log { base: 10.0 };
    empty_h.axes[0].config.xlim = Some((1.0, 200.0));
    empty_h.axes[0].config.ylim = Some((0.0, 4.0));
    let empty_h_pdf = render_pdf_with_compression(&empty_h, false).unwrap();
    assert_valid_pdf(&empty_h_pdf);

    let mut fig_h = empty_h.clone();
    fig_h.axes[0].add_series(SeriesSpec::Histogram {
        values,
        bins: 4,
        range: Some((0.0, 4.0)),
        density: false,
        cumulative: false,
        horizontal: true,
        color: hist_fill,
        edgecolor: Some(Color::BLACK),
        alpha: 1.0,
        label: None,
        hatch: HatchPattern::None,
        zorder: 2,
    });
    let pdf_h = render_pdf_with_compression(&fig_h, false).unwrap();
    assert_valid_pdf(&pdf_h);
    assert_ne!(pdf_h, empty_h_pdf, "log-x histogram bins were dropped");
    let fills_empty_h = count_pdf_filled_closed_paths(&empty_h_pdf);
    let fills_hist_h = count_pdf_filled_closed_paths(&pdf_h);
    assert!(
        fills_hist_h >= fills_empty_h + 4,
        "expected >= 4 extra filled rect paths for 4 horizontal log-x histogram bins (empty={fills_empty_h}, hist={fills_hist_h})"
    );
}
