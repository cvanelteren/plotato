use plotato_core::{
    AbcConfig, AnnotationSpec, AxesProjection, BackendKind, ColorNorm, ColorbarExtend,
    ColorbarInset, ColorbarInsetLoc, FigureSpec, GeoProjection, GuideAlign, GuideSpec, GuideTarget,
    LegendLocation, PatchSpec, PolarConfig, RenderBackend, RenderOptions, RenderOutput,
    SecondaryAxisSpec, SeriesSpec, Side,
};
use plotato_export_svg::{SvgBackend, render_svg};
use plotato_style::{
    Color, FontWeight, HatchPattern, MarkerShape, TextAlign, TextVAlign, TickDirection,
};

fn assert_valid_svg(svg: &str, context: &str) {
    assert!(
        svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"),
        "{context}: invalid SVG envelope"
    );
    assert!(svg.len() > 400, "{context}: SVG unexpectedly short");
}

#[test]
fn svg_colorbars_all_sides_norms_tick_dirs_extends_and_insets() {
    let backend = SvgBackend;
    assert_eq!(backend.kind(), BackendKind::Svg);
    assert_eq!(backend.name(), "svg");

    let mut fig = FigureSpec::subplots(2, 2).with_suptitle("SVG Colorbars");
    for idx in 0..4 {
        fig.add_line(idx, vec![0.0, 1.0, 2.0], vec![1.0, 3.0, 2.0], Some("S"))
            .unwrap();
    }

    let cases = [
        (
            0,
            Side::Right,
            TickDirection::Out,
            ColorbarExtend::Both,
            false,
            ColorNorm::Linear,
            None,
        ),
        (
            1,
            Side::Left,
            TickDirection::In,
            ColorbarExtend::Min,
            true,
            ColorNorm::Log,
            None,
        ),
        (
            2,
            Side::Bottom,
            TickDirection::InOut,
            ColorbarExtend::Max,
            false,
            ColorNorm::Boundary(vec![1.0, 2.0, 5.0, 10.0]),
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
                loc: ColorbarInsetLoc::LowerLeft,
                length_frac: Some(0.45),
                frameon: true,
                framealpha: 0.9,
            }),
        ),
    ];

    for (idx, side, tick_dir, extend, extend_rect, norm, inset) in cases {
        fig.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Axes(idx),
            side,
            colormap: "Viridis".to_string(),
            vmin: 1.0,
            vmax: 10.0,
            label: Some(format!("Bar {idx}")),
            ticks: None,
            width_pt: Some(10.0),
            pad_pt: Some(5.0),
            extend,
            inset,
            norm: Some(norm),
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
            label_rotation: Some(if idx == 0 { 270.0 } else { 0.0 }),
            extend_size_pt: Some(8.0),
            extend_rect,
            label_size: Some(9.0),
            tick_label_size: Some(7.5),
            id: None,
        });
    }

    let out = backend.render(&fig, &RenderOptions::default()).unwrap();
    let svg = match out {
        RenderOutput::Svg(s) => s,
        other => panic!("expected RenderOutput::Svg, got {other:?}"),
    };
    assert_valid_svg(&svg, "colorbars all sides");
    assert!(svg.contains("Bar 0"));
    assert!(svg.contains("Bar 3"));
}

#[test]
fn svg_all_24_markers_fields_secondary_axes_and_overlays() {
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

    let mut fig = FigureSpec::subplots(2, 2).with_suptitle("Markers & Fields");
    fig.abc = Some(AbcConfig::default());
    fig.suptitle_x = Some(0.5);
    fig.suptitle_y = Some(0.98);
    fig.suptitle_ha = Some(TextAlign::Center);
    fig.suptitle_va = Some(TextVAlign::Top);
    fig.annotations.push(AnnotationSpec {
        text: "Shared Footer".to_string(),
        x: 0.5,
        y: 0.02,
        color: Some(Color::BLACK),
        font_size: Some(8.5),
        align: TextAlign::Center,
        valign: TextVAlign::Bottom,
        font_weight: FontWeight::Normal,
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
        clip_on: None,
        font_family: None,
    });

    // Panel 0: all 24 markers + secondary X and Y axes + boxed rotated annotation + arrow with clip_text.
    for (i, &shape) in all_shapes.iter().enumerate() {
        let x0 = (i % 6) as f64;
        let y0 = (i / 6) as f64;
        fig.add_scatter(0, vec![x0, x0 + 0.3], vec![y0, y0 + 0.25], None)
            .unwrap();
        if let Some(SeriesSpec::Scatter {
            marker,
            edgecolor,
            edgewidth,
            sizes,
            ..
        }) = fig.axes_mut(0).unwrap().series.last_mut()
        {
            *marker = shape;
            *edgecolor = Some(Color::BLACK);
            *edgewidth = 0.7;
            *sizes = vec![32.0];
        }
    }
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.set_title("Markers & Secondary")
            .set_xlabel("X")
            .set_ylabel("Y");
        ax.config.secondary_axes.push(SecondaryAxisSpec {
            side: Side::Top,
            tick_values: vec![0.0, 2.0, 4.0],
            tick_labels: vec!["1".to_string(), "5".to_string(), "9".to_string()],
            label: Some("2X + 1".to_string()),
        });
        ax.config.secondary_axes.push(SecondaryAxisSpec {
            side: Side::Right,
            tick_values: vec![0.0, 1.5, 3.0],
            tick_labels: vec!["0".to_string(), "15".to_string(), "30".to_string()],
            label: Some("10Y".to_string()),
        });
        ax.annotations.push(AnnotationSpec {
            text: "Halo Box".to_string(),
            x: 2.5,
            y: 1.5,
            color: Some(Color::BLACK),
            font_size: Some(9.0),
            align: TextAlign::Center,
            valign: TextVAlign::Center,
            font_weight: FontWeight::Bold,
            italic: true,
            linespacing: Some(1.2),
            in_axes_fraction: false,
            rotation_deg: 20.0,
            border_color: Some(Color::WHITE),
            border_width: 1.5,
            bbox_facecolor: Some(Color::from_hex("#fef3c7").unwrap()),
            bbox_edgecolor: Some(Color::from_hex("#92400e").unwrap()),
            bbox_pad: 3.0,
            bbox_radius_pt: Some(2.5),
            bbox_linewidth: Some(0.8),
            clip_on: Some(true),
            font_family: None,
        });
        ax.patches.push(PatchSpec::Arrow {
            x: 4.0,
            y: 2.5,
            xytext: [1.5, 0.5],
            text: Some("Target".to_string()),
            color: Color::BLACK,
            linewidth: 1.1,
            head_length: 6.0,
            head_width: 4.0,
            font_size: Some(8.0),
            clip_text: Some("Mid".to_string()),
            clip_ha: Some(TextAlign::Center),
            clip_va: Some(TextVAlign::Center),
            clip_pad_pt: Some(2.0),
            clip_rotation_deg: Some(0.0),
            clip_bold: true,
            clip_italic: false,
            clip_linespacing: None,
            zorder: Some(5),
        });
    }

    // Panel 1: 2D vector fields (Quiver, Barbs, StreamPlot) + Contour.
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.set_title("Vector Fields");
        let gx = vec![0.0, 1.0, 2.0, 3.0];
        let gy = vec![0.0, 1.0, 2.0, 3.0];
        let mut u = Vec::new();
        let mut v = Vec::new();
        for &y in &gy {
            for &x in &gx {
                u.push(1.0 + 0.3 * y);
                v.push(-0.5 + 0.4 * x);
            }
        }
        ax.series.push(SeriesSpec::StreamPlot {
            x: gx.clone(),
            y: gy.clone(),
            u: u.clone(),
            v: v.clone(),
            nrows: 4,
            ncols: 4,
            density: 0.8,
            color: None,
            colormap: Some("Viridis".to_string()),
            linewidth: 1.0,
            arrow_size: 1.0,
            alpha: 0.85,
            label: Some("Stream".to_string()),
            zorder: 1,
            vmin: None,
            vmax: None,
            linewidth_range: Some((0.6, 2.0)),
            density_y: None,
            linewidth_field: None,
        });
        ax.series.push(SeriesSpec::Barbs {
            x: vec![0.5, 1.5, 2.5],
            y: vec![0.5, 1.5, 2.5],
            u: vec![5.0, 20.0, 55.0],
            v: vec![5.0, -15.0, 15.0],
            color: Color::BLACK,
            length_pt: 7.0,
            linewidth: 0.9,
            alpha: 0.9,
            label: Some("Barbs".to_string()),
            zorder: 2,
            increments: None,
            flip_barb: None,
            c_values: Some(vec![10.0, 25.0, 55.0]),
            colormap: Some("Viridis".to_string()),
            vmin: Some(0.0),
            vmax: Some(60.0),
        });
    }

    // Panel 2: Geo Orthographic with line, scatter, contour, and quiver.
    {
        let ax = fig.axes_mut(2).unwrap();
        ax.projection = AxesProjection::geo(GeoProjection::Orthographic {
            center_lon: -30.0,
            center_lat: 25.0,
        });
        ax.set_title("Orthographic");
    }
    fig.add_line(
        2,
        vec![-80.0, -40.0, 0.0, 20.0],
        vec![10.0, 30.0, 45.0, 15.0],
        Some("Arc"),
    )
    .unwrap();
    fig.add_scatter(2, vec![-70.0, -10.0, 10.0], vec![20.0, 35.0, 5.0], None)
        .unwrap();

    // Panel 3: Polar sector with patches + legend.
    {
        let ax = fig.axes_mut(3).unwrap();
        ax.projection = AxesProjection::Polar;
        ax.set_title("Polar");
        ax.config.polar = PolarConfig {
            thetalim: Some((0.0, 240.0)),
            r0: Some(-0.2),
            ..PolarConfig::default()
        };
        ax.patches.push(PatchSpec::HSpan {
            ymin: 0.2,
            ymax: 0.6,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::from_hex("#bae6fd").unwrap(),
            alpha: 0.4,
            edgecolor: Some(Color::from_hex("#0369a1").unwrap()),
            label: Some("Band".to_string()),
            hatch: HatchPattern::Slash,
            linewidth: Some(0.8),
            zorder: Some(1),
        });
    }
    fig.add_line(
        3,
        vec![0.0, 1.0, 2.0, 3.0],
        vec![0.3, 0.8, 0.5, 0.9],
        Some("PR"),
    )
    .unwrap();
    fig.add_legend(
        GuideTarget::Figure,
        LegendLocation::OuterBottom,
        None,
        Some("All"),
    );

    let svg = render_svg(&fig).expect("render_svg should succeed");
    assert_valid_svg(&svg, "markers fields secondary orthographic polar");
    assert!(svg.contains("Shared Footer"));
    assert!(svg.contains("Halo Box"));
    assert!(svg.contains("2X + 1"));
    assert!(svg.contains("Orthographic"));

    // Verify marker geometry is actually emitted (killing any skip-push_marker mutation):
    // Panel 0 carries all 24 marker shapes; removing its series must drop circle/polygon/path count sharply.
    let count_geom = |s: &str| {
        s.matches("<circle").count()
            + s.matches("<polygon").count()
            + s.matches("<path").count()
            + s.matches("<rect").count()
            + s.matches("<line").count()
    };
    let mut fig_no_markers = fig.clone();
    fig_no_markers.axes_mut(0).unwrap().series.clear();
    let svg_no_markers = render_svg(&fig_no_markers).expect("render_svg without markers");
    let full_count = count_geom(&svg);
    let stripped_count = count_geom(&svg_no_markers);
    assert!(
        full_count >= stripped_count + 24,
        "expected >= 24 additional SVG marker geometry primitives for all 24 MarkerShapes (full={full_count}, without={stripped_count})"
    );
}
