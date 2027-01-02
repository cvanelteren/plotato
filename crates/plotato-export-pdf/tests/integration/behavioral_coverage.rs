use plotato_core::{
    AxesProjection, BackendKind, ColorNorm, ColorbarExtend, ColorbarInset, ColorbarInsetLoc,
    FigureSpec, GuideAlign, GuideSpec, GuideTarget, PatchSpec, PolarConfig, RenderBackend,
    RenderOptions, RenderOutput, SeriesSpec, Side, StepMode, TextMode,
};
use plotato_export_pdf::{
    PdfBackend, PdfError, render_pdf, render_pdf_with_compression,
    render_pdf_with_layout_and_compression,
};
use plotato_layout::solve_layout;
use plotato_style::{Color, FontWeight, HatchPattern, LineStyle, MarkerShape, TickDirection};

fn decompress_pdf_streams(pdf: &[u8]) -> Vec<Vec<u8>> {
    use std::io::Read;
    let mut out = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = pdf[pos..].windows(6).position(|w| w == b"stream") {
        let mut s_start = pos + rel + 6;
        if pdf.get(s_start) == Some(&b'\r') {
            s_start += 1;
        }
        if pdf.get(s_start) == Some(&b'\n') {
            s_start += 1;
        }
        let Some(end_rel) = pdf[s_start..].windows(9).position(|w| w == b"endstream") else {
            break;
        };
        let mut raw = &pdf[s_start..s_start + end_rel];
        while raw.ends_with(b"\n") || raw.ends_with(b"\r") {
            raw = &raw[..raw.len() - 1];
        }
        let mut dec = Vec::new();
        let mut z = flate2::read::ZlibDecoder::new(raw);
        if z.read_to_end(&mut dec).is_ok() && !dec.is_empty() {
            out.push(dec);
        } else if !raw.is_empty() {
            out.push(raw.to_vec());
        }
        pos = s_start + end_rel + 9;
    }
    out
}

fn assert_valid_pdf(pdf: &[u8], context: &str) {
    assert!(
        pdf.len() > 256,
        "{context}: PDF unexpectedly small ({} bytes)",
        pdf.len()
    );
    assert!(pdf.starts_with(b"%PDF-"), "{context}: missing %PDF- header");
    let tail = String::from_utf8_lossy(&pdf[pdf.len().saturating_sub(64)..]);
    assert!(
        tail.contains("%%EOF"),
        "{context}: missing %%EOF trailer: {tail:?}"
    );
    assert!(
        pdf.windows(5).any(|w| w == b"/Page") && pdf.windows(9).any(|w| w == b"/Contents"),
        "{context}: PDF missing /Page or /Contents dictionary entries"
    );
    let streams = decompress_pdf_streams(pdf);
    assert!(
        !streams.is_empty(),
        "{context}: PDF contains no decodable content/resource streams"
    );
    let has_drawing_ops = streams.iter().any(|s| {
        let text = String::from_utf8_lossy(s);
        text.contains(" re")
            || text.contains(" m\n")
            || text.contains(" l\n")
            || text.contains(" S\n")
            || text.contains(" f\n")
            || text.contains(" Do")
            || text.contains("Tj")
            || text.contains("TJ")
    });
    assert!(
        has_drawing_ops,
        "{context}: decompressed PDF streams lack drawing/text/XObject operators"
    );
}

#[test]
fn pdf_backend_trait_and_error_paths() {
    let backend = PdfBackend;
    assert_eq!(backend.kind(), BackendKind::Pdf);
    assert_eq!(backend.name(), "pdf");

    let mut fig = FigureSpec::subplots(1, 1);
    fig.text_mode = TextMode::Typst;
    fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 1.5], Some("Curve"))
        .unwrap();
    let out = backend
        .render(&fig, &RenderOptions::default())
        .expect("PdfBackend::render should succeed");
    match out {
        RenderOutput::Pdf(bytes) => assert_valid_pdf(&bytes, "PdfBackend::render"),
        other => panic!("expected RenderOutput::Pdf, got {other:?}"),
    }

    // Custom font family triggers non-default font loader branch.
    let mut custom_font_fig = FigureSpec::subplots(1, 1);
    custom_font_fig
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    let mut layout = solve_layout(&custom_font_fig).unwrap();
    layout.theme.font_families = vec!["DejaVu Serif".to_string(), "serif".to_string()];
    let pdf = render_pdf_with_layout_and_compression(&custom_font_fig, &layout, true).unwrap();
    assert_valid_pdf(&pdf, "custom font family");

    // Non-positive or non-finite page dimensions return PdfError::Generation.
    layout.figure_width_pt = 0.0;
    let err = render_pdf_with_layout_and_compression(&custom_font_fig, &layout, true)
        .expect_err("zero page width must fail");
    assert!(
        matches!(err, PdfError::Generation(ref msg) if msg.contains("invalid page dimensions")),
        "unexpected error: {err:?}"
    );

    layout.figure_width_pt = f64::NAN;
    let err_nan = render_pdf_with_layout_and_compression(&custom_font_fig, &layout, true)
        .expect_err("NaN page width must fail");
    assert!(matches!(err_nan, PdfError::Generation(_)));
}

#[test]
fn dense_scatter_circle_stamp_opaque_and_translucent_with_edge_clipping() {
    let n = 3_150usize;
    // Include boundary points (0.0, 1.0) so clipped and unclipped stamp blits both execute.
    let xs: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / (n - 1) as f64;
            if i % 97 == 0 {
                0.0
            } else if i % 101 == 0 {
                1.0
            } else {
                t
            }
        })
        .collect();
    let ys: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / (n - 1) as f64;
            if i % 89 == 0 {
                0.0
            } else if i % 103 == 0 {
                1.0
            } else {
                0.5 + 0.49 * (t * 37.0).sin()
            }
        })
        .collect();
    let c_vals: Vec<f64> = (0..n).map(|i| i as f64 / n as f64).collect();

    // Case 1: Opaque constant-radius circles (fast stamp path, fa == 255).
    let mut fig = FigureSpec::subplots(1, 2);
    fig.add_scatter(0, xs.clone(), ys.clone(), Some("OpaqueStamp"))
        .unwrap();
    if let Some(SeriesSpec::Scatter {
        sizes,
        alpha,
        edgecolor,
        edgewidth,
        c_values,
        colormap,
        ..
    }) = fig.axes_mut(0).unwrap().series.last_mut()
    {
        *sizes = vec![16.0];
        *alpha = 1.0;
        *edgecolor = None;
        *edgewidth = 0.0;
        *c_values = Some(c_vals.clone());
        *colormap = Some("Viridis".to_string());
    }
    if let Some(ax) = fig.axes_mut(0) {
        ax.config.xlim = Some((0.0, 1.0));
        ax.config.ylim = Some((0.0, 1.0));
    }

    // Case 2: Translucent constant-radius circles (fast stamp path, fa < 255).
    fig.add_scatter(1, xs, ys, Some("AlphaStamp")).unwrap();
    if let Some(SeriesSpec::Scatter {
        sizes,
        alpha,
        edgecolor,
        edgewidth,
        ..
    }) = fig.axes_mut(1).unwrap().series.last_mut()
    {
        *sizes = vec![9.0];
        *alpha = 0.45;
        *edgecolor = None;
        *edgewidth = 0.0;
    }
    if let Some(ax) = fig.axes_mut(1) {
        ax.config.xlim = Some((0.0, 1.0));
        ax.config.ylim = Some((0.0, 1.0));
    }

    let pdf = render_pdf_with_compression(&fig, false).unwrap();
    assert_valid_pdf(&pdf, "dense circle stamp scatter");
    let raw = String::from_utf8_lossy(&pdf);
    assert!(
        raw.contains("/Image") || raw.contains("/XObject"),
        "dense circle stamp scatter should embed raster image XObjects"
    );
}

#[test]
fn dense_scatter_general_rasterizer_covers_all_marker_shapes_and_edges() {
    let n = 3_050usize;
    let xs: Vec<f64> = (0..n).map(|i| (i as f64) / (n as f64)).collect();
    let ys: Vec<f64> = (0..n)
        .map(|i| 0.5 + 0.45 * ((i as f64) * 0.13).cos())
        .collect();
    let var_sizes: Vec<f64> = (0..n).map(|i| 6.0 + (i % 5) as f64 * 3.0).collect();

    // Group 1: variable-size opaque circles + edged circles + squares + diamonds + triangles.
    let shapes_a = [
        (MarkerShape::Circle, None, 1.0_f32, true),
        (MarkerShape::Circle, Some(Color::BLACK), 0.7, false),
        (MarkerShape::Square, None, 0.85, false),
        (MarkerShape::Diamond, None, 0.85, false),
        (MarkerShape::TriangleUp, None, 0.85, false),
        (MarkerShape::TriangleDown, None, 0.85, false),
        (MarkerShape::TriangleLeft, None, 0.85, false),
        (MarkerShape::TriangleRight, None, 0.85, false),
    ];

    let mut fig_a = FigureSpec::subplots(2, 4);
    for (idx, &(shape, edge, alpha_val, use_var_sizes)) in shapes_a.iter().enumerate() {
        fig_a
            .add_scatter(idx, xs.clone(), ys.clone(), None)
            .unwrap();
        if let Some(SeriesSpec::Scatter {
            marker,
            edgecolor,
            edgewidth,
            alpha,
            sizes,
            ..
        }) = fig_a.axes_mut(idx).unwrap().series.last_mut()
        {
            *marker = shape;
            *edgecolor = edge;
            *edgewidth = if edge.is_some() { 0.8 } else { 0.0 };
            *alpha = alpha_val;
            *sizes = if use_var_sizes {
                var_sizes.clone()
            } else {
                vec![20.0]
            };
        }
    }
    let pdf_a = render_pdf(&fig_a).unwrap();
    assert_valid_pdf(&pdf_a, "dense scatter rasterizer group A");

    // Group 2: stroke-only, half-circle, filled X/+, point, pixel, tri_* markers.
    let shapes_b = [
        (MarkerShape::Plus, Some(Color::BLACK)),
        (MarkerShape::Cross, None),
        (MarkerShape::HLine, Some(Color::BLACK)),
        (MarkerShape::VLine, None),
        (MarkerShape::HalfCircleLeft, Some(Color::BLACK)),
        (MarkerShape::XFilled, Some(Color::BLACK)),
        (MarkerShape::PlusFilled, Some(Color::BLACK)),
        (MarkerShape::Point, None),
        (MarkerShape::Pixel, None),
        (MarkerShape::TriDown, None),
        (MarkerShape::TriUp, Some(Color::BLACK)),
        (MarkerShape::TriLeft, None),
        (MarkerShape::TriRight, None),
    ];

    let mut fig_b = FigureSpec::subplots(3, 5);
    for (idx, &(shape, edge)) in shapes_b.iter().enumerate() {
        fig_b
            .add_scatter(idx, xs.clone(), ys.clone(), None)
            .unwrap();
        if let Some(SeriesSpec::Scatter {
            marker,
            edgecolor,
            edgewidth,
            alpha,
            sizes,
            ..
        }) = fig_b.axes_mut(idx).unwrap().series.last_mut()
        {
            *marker = shape;
            *edgecolor = edge;
            *edgewidth = if edge.is_some() { 0.7 } else { 0.0 };
            *alpha = 0.8;
            *sizes = vec![18.0];
        }
    }
    let pdf_b = render_pdf(&fig_b).unwrap();
    assert_valid_pdf(&pdf_b, "dense scatter rasterizer group B");
}

#[test]
fn vector_markers_all_shapes_and_line_marker_modes() {
    let all_shapes = [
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
    ];

    let mut fig = FigureSpec::subplots(1, 2);
    for (i, &shape) in all_shapes.iter().enumerate() {
        let x0 = (i % 6) as f64;
        let y0 = (i / 6) as f64;
        // Left panel: line markers (both opaque batched and translucent per-marker paths).
        fig.add_line(0, vec![x0, x0 + 0.4], vec![y0, y0 + 0.3], None)
            .unwrap();
        if let Some(SeriesSpec::Line {
            marker,
            markersize,
            markeredgecolor,
            markeredgewidth,
            alpha,
            ..
        }) = fig.axes_mut(0).unwrap().series.last_mut()
        {
            *marker = shape;
            *markersize = 6.0;
            *markeredgecolor = if i % 2 == 0 { Some(Color::BLACK) } else { None };
            *markeredgewidth = Some(0.8);
            *alpha = if i % 3 == 0 { 0.6 } else { 1.0 };
        }

        // Right panel: small vector scatter with colormap and edges.
        fig.add_scatter(1, vec![x0, x0 + 0.5], vec![y0, y0 + 0.4], None)
            .unwrap();
        if let Some(SeriesSpec::Scatter {
            marker,
            edgecolor,
            edgewidth,
            alpha,
            sizes,
            c_values,
            colormap,
            ..
        }) = fig.axes_mut(1).unwrap().series.last_mut()
        {
            *marker = shape;
            *edgecolor = Some(Color::BLACK);
            *edgewidth = 0.7;
            *alpha = if i % 2 == 0 { 0.75 } else { 1.0 };
            *sizes = vec![36.0, 49.0];
            *c_values = Some(vec![0.2, 0.8]);
            *colormap = Some("Plasma".to_string());
        }
    }

    let pdf = render_pdf(&fig).unwrap();
    assert_valid_pdf(&pdf, "all 24 vector marker shapes");
}

#[test]
fn dense_lines_decimation_monotonic_nonmonotonic_and_steps() {
    let n = 4_600usize;
    let mut fig = FigureSpec::subplots(2, 2);

    // Panel 0: monotonic X dense line with NaN gaps (hits XColumnBucket min/max envelope).
    let mut xm: Vec<f64> = (0..n).map(|i| i as f64 / n as f64 * 10.0).collect();
    let mut ym: Vec<f64> = xm
        .iter()
        .enumerate()
        .map(|(i, &x)| (x * 15.0).sin() + if i % 2 == 0 { 0.4 } else { -0.4 })
        .collect();
    xm[1500] = f64::NAN;
    ym[1500] = f64::NAN;
    xm[3000] = f64::NAN;
    ym[3000] = f64::NAN;
    fig.add_line(0, xm, ym, Some("MonoDense")).unwrap();

    // Panel 1: non-monotonic X dense spiral with NaN gaps.
    let mut xn = Vec::with_capacity(n);
    let mut yn = Vec::with_capacity(n);
    for i in 0..n {
        if i == 2000 {
            xn.push(f64::NAN);
            yn.push(f64::NAN);
        } else {
            let t = i as f64 * 0.02;
            let r = 0.2 + 0.0002 * i as f64;
            xn.push(r * t.cos());
            yn.push(r * t.sin());
        }
    }
    fig.add_line(1, xn, yn, Some("NonMonoDense")).unwrap();

    // Panel 2: StepMode::Pre, Post, Mid with custom dash pattern and dash_offset.
    for (idx, step_mode) in [StepMode::Pre, StepMode::Post, StepMode::Mid]
        .into_iter()
        .enumerate()
    {
        let shift = idx as f64 * 1.5;
        fig.add_line(
            2,
            vec![0.0, 1.0, 2.0, f64::NAN, 3.0, 4.0],
            vec![
                shift,
                shift + 1.0,
                shift + 0.4,
                f64::NAN,
                shift + 1.2,
                shift + 0.8,
            ],
            None,
        )
        .unwrap();
        if let Some(SeriesSpec::Line {
            step,
            linestyle,
            dash_pattern,
            dash_offset,
            ..
        }) = fig.axes_mut(2).unwrap().series.last_mut()
        {
            *step = step_mode;
            *linestyle = LineStyle::Dashed;
            *dash_pattern = Some(vec![4.0, 2.0, 1.0, 2.0]);
            *dash_offset = Some(1.5);
        }
    }

    // Panel 3: LineStyle::None and zero-alpha early-exit branches.
    fig.add_line(3, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 1.5], None)
        .unwrap();
    if let Some(SeriesSpec::Line { linestyle, .. }) = fig.axes_mut(3).unwrap().series.last_mut() {
        *linestyle = LineStyle::None;
    }

    let pdf = render_pdf(&fig).unwrap();
    assert_valid_pdf(&pdf, "dense lines and step modes");
}

#[test]
fn polar_axes_renders_all_patch_variants_to_pdf() {
    let mut fig = FigureSpec::subplots(1, 1);
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.set_title("Polar Patches");
        ax.projection = AxesProjection::Polar;
        ax.config.polar = PolarConfig::default();
        ax.patches.push(PatchSpec::HLine {
            y: 0.6,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::from_hex("#2563eb").unwrap(),
            linewidth: 1.2,
            linestyle: LineStyle::Dashed,
            alpha: 0.9,
            label: Some("Ring".to_string()),
            zorder: Some(2),
            dash_pattern: None,
            dash_offset: None,
        });
        ax.patches.push(PatchSpec::VLine {
            x: std::f64::consts::FRAC_PI_4,
            ymin_frac: 0.1,
            ymax_frac: 0.95,
            color: Color::from_hex("#dc2626").unwrap(),
            linewidth: 1.0,
            linestyle: LineStyle::Dotted,
            alpha: 0.85,
            label: Some("Ray".to_string()),
            zorder: Some(2),
            dash_pattern: None,
            dash_offset: None,
        });
        ax.patches.push(PatchSpec::HSpan {
            ymin: 0.2,
            ymax: 0.4,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::from_hex("#93c5fd").unwrap(),
            alpha: 0.35,
            edgecolor: Some(Color::from_hex("#1d4ed8").unwrap()),
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: Some(1),
        });
        ax.patches.push(PatchSpec::VSpan {
            xmin: 0.5,
            xmax: 1.2,
            ymin_frac: 0.2,
            ymax_frac: 0.9,
            color: Color::from_hex("#fde68a").unwrap(),
            alpha: 0.35,
            edgecolor: Some(Color::from_hex("#b45309").unwrap()),
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: Some(1),
        });
        ax.patches.push(PatchSpec::Polygon {
            points: vec![[0.0, 0.3], [1.0, 0.7], [2.2, 0.5]],
            facecolor: Color::from_hex("#34d399").unwrap(),
            edgecolor: Some(Color::from_hex("#065f46").unwrap()),
            edgewidth: 1.0,
            alpha: 0.6,
            hatch: HatchPattern::None,
            zorder: Some(3),
            exclude_from_bounds: false,
        });
        ax.patches.push(PatchSpec::Rect {
            x: 2.5,
            y: 0.3,
            width: 0.8,
            height: 0.4,
            facecolor: Color::from_hex("#c084fc").unwrap(),
            edgecolor: Some(Color::from_hex("#6b21a8").unwrap()),
            edgewidth: 0.9,
            alpha: 0.6,
            hatch: HatchPattern::None,
            zorder: Some(3),
        });
        ax.patches.push(PatchSpec::Circle {
            cx: 4.0,
            cy: 0.5,
            radius: 0.12,
            facecolor: Color::from_hex("#fb7185").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.8,
            alpha: 0.75,
            hatch: HatchPattern::None,
            zorder: Some(4),
        });
        ax.patches.push(PatchSpec::Arrow {
            x: 5.0,
            y: 0.8,
            xytext: [4.5, 0.25],
            text: Some("Peak".to_string()),
            color: Color::BLACK,
            linewidth: 1.2,
            head_length: 6.0,
            head_width: 4.0,
            font_size: Some(8.5),
            clip_text: None,
            clip_ha: None,
            clip_va: None,
            clip_pad_pt: None,
            clip_rotation_deg: None,
            clip_bold: false,
            clip_italic: false,
            clip_linespacing: None,
            zorder: Some(5),
        });
    }
    fig.add_line(
        0,
        vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, std::f64::consts::TAU],
        vec![0.3, 0.7, 0.5, 0.9, 0.6, 0.8, 0.3],
        Some("PolarLine"),
    )
    .unwrap();

    let pdf = render_pdf(&fig).unwrap();
    assert_valid_pdf(&pdf, "polar patches PDF");
}

#[test]
fn colorbars_all_sides_tick_dirs_minor_ticks_extends_and_norms() {
    let mut fig = FigureSpec::subplots(2, 2);
    for idx in 0..4 {
        fig.add_line(idx, vec![0.0, 1.0], vec![0.0, 1.0], None)
            .unwrap();
    }

    let configs = [
        (
            0,
            Side::Right,
            TickDirection::Out,
            ColorbarExtend::Both,
            false,
            Some(ColorNorm::Linear),
            None,
        ),
        (
            1,
            Side::Left,
            TickDirection::In,
            ColorbarExtend::Min,
            true,
            Some(ColorNorm::Log),
            None,
        ),
        (
            2,
            Side::Bottom,
            TickDirection::InOut,
            ColorbarExtend::Max,
            false,
            Some(ColorNorm::Boundary(vec![1.0, 2.0, 4.0, 8.0, 16.0])),
            None,
        ),
        (
            3,
            Side::Top,
            TickDirection::Out,
            ColorbarExtend::Both,
            true,
            Some(ColorNorm::TwoSlope { vcenter: 5.0 }),
            Some(ColorbarInset {
                loc: ColorbarInsetLoc::UpperLeft,
                length_frac: Some(0.45),
                frameon: true,
                framealpha: 0.9,
            }),
        ),
    ];

    for (idx, side, tick_dir, extend, extend_rect, norm, inset) in configs {
        fig.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Axes(idx),
            side,
            colormap: "Viridis".to_string(),
            vmin: 1.0,
            vmax: 16.0,
            label: Some(format!("Scale {idx}")),
            ticks: None,
            width_pt: Some(10.0),
            pad_pt: Some(6.0),
            extend,
            inset,
            norm,
            length_frac: Some(0.85),
            draw_edges: true,
            reverse: idx % 2 == 1,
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
            extend_size_pt: Some(8.0),
            extend_rect,
            label_size: Some(9.0),
            tick_label_size: Some(7.5),
            id: Some((idx + 1) as u64),
        });
    }

    let pdf = render_pdf(&fig).unwrap();
    assert_valid_pdf(&pdf, "colorbars all sides and norms");
}
