use super::assert_valid_svg_xml;
use crate::{SvgError, render_svg, render_svg_with_layout};
use base64::Engine as _;
use plotato_core::{
    AbcConfig, AbcLocation, AxesProjection, BoxGroupData, FigureSpec, GuideTarget, Interpolation,
    LegendLocation, SeriesSpec, Side, StepMode, ViolinGroupData,
};
use plotato_layout::solve_layout;
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape};

#[test]
fn line_nan_splitting_step_modes_and_linestyles() {
    let mut fig = FigureSpec::subplots(1, 1);
    let ax = fig.axes_mut(0).unwrap();
    ax.add_series(SeriesSpec::Line {
        x: vec![0.0, 1.0, f64::NAN, 3.0, 4.0],
        y: vec![1.0, 2.0, 99.0, 3.0, f64::INFINITY],
        label: Some("Gapped".to_string()),
        color: Color::rgb(0.1, 0.3, 0.7),
        linewidth: 1.5,
        linestyle: LineStyle::Dashed,
        marker: MarkerShape::Circle,
        markersize: 4.0,
        alpha: 0.85,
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
    ax.add_series(SeriesSpec::Line {
        x: vec![0.0, 1.0, 2.0],
        y: vec![0.5, 1.5, 1.0],
        label: None,
        color: Color::rgb(0.8, 0.2, 0.2),
        linewidth: 1.2,
        linestyle: LineStyle::DashDot,
        marker: MarkerShape::None,
        markersize: 4.0,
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

    let svg = render_svg(&fig).unwrap();
    // Two separate M subpaths inside the first line because of NaN/Inf split
    let m_count = svg.matches("M ").count();
    assert!(
        m_count >= 2,
        "expected multiple M commands for NaN split, got {m_count}"
    );
    assert!(svg.contains("stroke-dasharray="));
    // Only 3 finite points in first line -> 3 marker circles
    assert_eq!(svg.matches("<circle ").count(), 3);
}

#[test]
fn scatter_all_nine_marker_shapes_and_colormap() {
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
    let mut fig = FigureSpec::subplots(1, 1);
    let ax = fig.axes_mut(0).unwrap();
    for (i, &marker) in shapes.iter().enumerate() {
        ax.add_series(SeriesSpec::Scatter {
            x: vec![i as f64, i as f64 + 0.5],
            y: vec![1.0, 2.0],
            sizes: vec![16.0, 36.0],
            color: Color::rgb(0.2, 0.5, 0.8),
            c_values: Some(vec![0.0, 1.0]),
            colormap: Some("Viridis".to_string()),
            vmin: Some(0.0),
            vmax: Some(1.0),
            marker,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.9,
            label: None,
            zorder: i as i32,
            source_len: None,
            source_indices: None,
        });
    }
    let svg = render_svg(&fig).unwrap();
    assert!(svg.contains("<circle "));
    assert!(svg.contains("<polygon "));
    assert!(svg.contains("<path d=\"M "));
    assert!(svg.contains("<rect "));
}

#[test]
fn multi_subplot_statistical_and_2d_field_series() {
    let mut fig = FigureSpec::subplots(2, 4)
        .with_suptitle("All 2D Series")
        .with_abc(AbcConfig {
            style: "(a)".to_string(),
            loc: AbcLocation::UpperLeftOuter,
        });
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    // 0: Bar (vertical + horizontal)
    fig.axes_mut(0).unwrap().add_series(SeriesSpec::Bar {
        positions: vec![0.0, 1.0, 2.0],
        heights: vec![3.0, 5.0, 2.0],
        bottoms: Some(vec![0.0, 1.0, 0.0]),
        width: 0.6,
        horizontal: false,
        color: Color::rgb(0.2, 0.4, 0.7),
        edgecolor: Some(Color::BLACK),
        edgewidth: 0.6,
        alpha: 1.0,
        label: Some("Bars".to_string()),
        category_labels: Some(vec!["A".into(), "B".into(), "C".into()]),
        hatch: HatchPattern::None,
        zorder: 1,
    });

    // 1: Histogram
    fig.axes_mut(1).unwrap().add_series(SeriesSpec::Histogram {
        values: vec![1.0, 1.2, 1.8, 2.0, 2.5, 2.8, 3.0, 3.5],
        bins: 4,
        range: Some((1.0, 4.0)),
        density: true,
        cumulative: false,
        horizontal: true,
        color: Color::rgb(0.8, 0.4, 0.2),
        edgecolor: Some(Color::BLACK),
        alpha: 0.85,
        label: Some("Hist".to_string()),
        hatch: HatchPattern::None,
        zorder: 1,
    });

    // 2: BoxPlot
    fig.axes_mut(2).unwrap().add_series(SeriesSpec::BoxPlot {
        groups: vec![
            BoxGroupData {
                label: Some("G1".into()),
                values: vec![1.0, 2.0, 3.0, 4.0, 5.0, 12.0],
            },
            BoxGroupData {
                label: Some("G2".into()),
                values: vec![2.0, 3.0, 4.0, 5.0, 6.0],
            },
        ],
        positions: vec![0.0, 1.0],
        width: 0.5,
        horizontal: false,
        show_fliers: true,
        show_means: true,
        color: Color::rgb(0.2, 0.6, 0.5),
        edgecolor: Color::BLACK,
        alpha: 0.7,
        label: Some("Box".to_string()),
        hatch: HatchPattern::None,
        zorder: 1,
    });

    // 3: ViolinPlot
    fig.axes_mut(3).unwrap().add_series(SeriesSpec::ViolinPlot {
        groups: vec![ViolinGroupData {
            label: Some("V1".into()),
            values: vec![1.0, 1.5, 2.0, 2.1, 2.5, 3.0, 3.8],
        }],
        positions: vec![0.0],
        width: 0.7,
        horizontal: true,
        side: plotato_core::ViolinSide::Both,
        show_box: true,
        show_median: true,
        color: Color::rgb(0.6, 0.4, 0.7),
        edgecolor: Color::BLACK,
        alpha: 0.75,
        label: Some("Violin".to_string()),
        zorder: 1,
    });

    // 4: FillBetween + ErrorBar
    {
        let ax4 = fig.axes_mut(4).unwrap();
        ax4.add_series(SeriesSpec::FillBetween {
            x: vec![0.0, 1.0, f64::NAN, 3.0, 4.0],
            y1: vec![1.0, 2.0, 0.0, 2.5, 3.0],
            y2: vec![0.0, 0.5, 0.0, 1.0, 1.5],
            color: Color::rgb(0.2, 0.5, 0.8),
            alpha: 0.3,
            edgecolor: Some(Color::rgb(0.1, 0.3, 0.6)),
            edgewidth: 0.5,
            label: Some("Band".to_string()),
            hatch: HatchPattern::None,
            zorder: 1,
        });
        ax4.add_series(SeriesSpec::ErrorBar {
            x: vec![0.5, 1.5, 3.5],
            y: vec![1.0, 1.5, 2.0],
            xerr: Some(vec![0.1, 0.2, 0.1]),
            yerr: Some(vec![0.3, 0.4, 0.2]),
            color: Color::BLACK,
            linewidth: 1.0,
            capsize: 3.0,
            xerr_low: None,
            yerr_low: None,
            ecolor: None,
            elinewidth: None,
            capthick: None,
            marker: MarkerShape::Diamond,
            markersize: 4.0,
            alpha: 1.0,
            label: Some("Err".to_string()),
            zorder: 2,
        });
    }

    // 5: Image (with base64 PNG verification)
    fig.axes_mut(5).unwrap().add_series(SeriesSpec::Image {
        data: vec![0.0, 1.0, 2.0, 3.0],
        nrows: 2,
        ncols: 2,
        extent: Some([0.0, 2.0, 0.0, 2.0]),
        colormap: "Fire".to_string(),
        vmin: Some(0.0),
        vmax: Some(3.0),
        origin_lower: true,
        interpolation: Interpolation::Nearest,
        alpha: 1.0,
        label: None,
        zorder: 1,
    });

    // 6: QuadMesh
    fig.axes_mut(6).unwrap().add_series(SeriesSpec::QuadMesh {
        x_edges: vec![0.0, 1.0, 2.0],
        y_edges: vec![0.0, 1.0, 2.0],
        z: vec![1.0, 2.0, 3.0, 4.0],
        nrows: 2,
        ncols: 2,
        colormap: "Ice".to_string(),
        vmin: None,
        vmax: None,
        alpha: 1.0,
        edgecolor: None,
        linewidth: None,
        label: None,
        zorder: 1,
    });

    // 7: Contour (filled + lines) & Quiver
    {
        let ax7 = fig.axes_mut(7).unwrap();
        let xs = vec![0.0, 1.0, 2.0];
        let ys = vec![0.0, 1.0, 2.0];
        let zs = vec![0.0, 1.0, 2.0, 1.0, 2.0, 3.0, 2.0, 3.0, 4.0];
        ax7.add_series(SeriesSpec::Contour {
            x: xs.clone(),
            y: ys.clone(),
            z: zs.clone(),
            nrows: 3,
            ncols: 3,
            levels: vec![0.5, 1.5, 2.5, 3.5],
            filled: true,
            extend: plotato_core::ColorbarExtend::Neither,
            colormap: "Viridis".to_string(),
            vmin: Some(0.0),
            vmax: Some(4.0),
            linewidth: 1.0,
            linestyles: None,
            alpha: 0.9,
            label: None,
            zorder: 1,
        });
        ax7.add_series(SeriesSpec::Contour {
            x: xs,
            y: ys,
            z: zs,
            nrows: 3,
            ncols: 3,
            levels: vec![1.0, 2.0, 3.0],
            filled: false,
            extend: plotato_core::ColorbarExtend::Neither,
            colormap: "Greys".to_string(),
            vmin: Some(0.0),
            vmax: Some(4.0),
            linewidth: 0.8,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder: 2,
        });
        ax7.add_series(SeriesSpec::Quiver {
            x: vec![0.5, 1.5],
            y: vec![0.5, 1.5],
            u: vec![0.4, -0.3],
            v: vec![0.5, 0.4],
            color: Color::BLACK,
            scale: None,
            linewidth: 1.0,
            head_length: 4.0,
            head_width: 3.0,
            alpha: 1.0,
            label: None,
            zorder: 3,
        });
    }

    fig.add_colorbar(
        GuideTarget::Axes(5),
        Side::Right,
        "Fire",
        0.0,
        3.0,
        Some("Intensity"),
    );
    fig.add_colorbar(
        GuideTarget::Axes(6),
        Side::Bottom,
        "Ice",
        1.0,
        4.0,
        Some("Depth"),
    );
    fig.add_legend(
        GuideTarget::Figure,
        LegendLocation::OuterBottom,
        None,
        Some("Series"),
    );

    let svg = render_svg(&fig).unwrap();
    assert!(svg.contains("(a)"));
    assert!(svg.contains("(h)"));
    assert!(svg.contains("image-rendering=\"pixelated\""));
    assert!(svg.contains("<linearGradient id=\"cb-grad-0\""));
    assert!(svg.contains("<linearGradient id=\"cb-grad-1\""));
    // Verify 32 stops per colorbar -> 64 total
    assert_eq!(svg.matches("<stop offset=").count(), 64);

    // Extract and verify base64 PNG header
    let prefix = "href=\"data:image/png;base64,";
    let start = svg.find(prefix).unwrap() + prefix.len();
    let end = svg[start..].find('"').unwrap() + start;
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(&svg[start..end])
        .unwrap();
    assert_eq!(&decoded[..8], b"\x89PNG\r\n\x1a\n");
}

#[test]
fn invalid_colormap_returns_style_error() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes_mut(0).unwrap().add_series(SeriesSpec::Image {
        data: vec![0.0, 1.0, 2.0, 3.0],
        nrows: 2,
        ncols: 2,
        extent: None,
        colormap: "NotARealColormap".to_string(),
        vmin: None,
        vmax: None,
        origin_lower: false,
        interpolation: Interpolation::Bilinear,
        alpha: 1.0,
        label: None,
        zorder: 1,
    });
    let err = render_svg(&fig).unwrap_err();
    assert!(matches!(err, SvgError::Style(_)));
}

#[test]
fn image_without_extent_matches_layout_plot_box() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes_mut(0).unwrap().add_series(SeriesSpec::Image {
        data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        nrows: 2,
        ncols: 3,
        extent: None,
        colormap: "Viridis".to_string(),
        vmin: None,
        vmax: None,
        origin_lower: false,
        interpolation: Interpolation::Bilinear,
        alpha: 1.0,
        label: None,
        zorder: 1,
    });
    let layout = solve_layout(&fig).unwrap();
    let pb = layout.axes[0].plot_box;
    let svg = render_svg_with_layout(&fig, &layout).unwrap();
    let expected_attrs = format!(
        "x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" preserveAspectRatio=\"none\"",
        pb.x, pb.y, pb.width, pb.height
    );
    assert!(svg.contains(&expected_attrs));
}

#[test]
fn hexbin_stem_pie_streamplot_and_all_eight_patches() {
    use plotato_core::PatchSpec;
    let mut fig = FigureSpec::subplots(2, 3);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    // 0: HexBin with Boundary norm
    fig.axes_mut(0).unwrap().add_series(SeriesSpec::HexBin {
        x: vec![0.1, 0.2, 0.15, 0.8, 0.85, 0.9, 0.5, 0.52, 0.51],
        y: vec![0.1, 0.2, 0.12, 0.8, 0.82, 0.85, 0.5, 0.49, 0.51],
        gridsize: 4,
        colormap: "Viridis".into(),
        vmin: Some(0.0),
        vmax: Some(4.0),
        norm: plotato_core::ColorNorm::Boundary(vec![0.0, 1.0, 2.0, 4.0]),
        alpha: 0.9,
        label: Some("Hex".into()),
        zorder: 1,
    });

    // 1: Stem
    fig.axes_mut(1).unwrap().add_series(SeriesSpec::Stem {
        x: vec![0.0, 1.0, 2.0, 3.0],
        y: vec![1.0, -0.5, 2.0, 1.2],
        baseline: 0.0,
        line_color: Color::rgb(0.2, 0.4, 0.7),
        marker_color: Color::rgb(0.8, 0.2, 0.2),
        linewidth: 1.2,
        markersize: 5.0,
        alpha: 1.0,
        label: Some("Stem".into()),
        zorder: 1,
    });

    // 2: Pie (explode + pct + mathtext label)
    fig.axes_mut(2).unwrap().add_series(SeriesSpec::Pie {
        values: vec![30.0, 45.0, 25.0],
        labels: vec!["$\\alpha$".into(), "Beta".into(), "$\\gamma$".into()],
        colors: vec![],
        explode: vec![0.0, 0.08, 0.0],
        start_angle_deg: 90.0,
        show_pct: true,
        alpha: 1.0,
        zorder: 1,
    });

    // 3: StreamPlot
    let xs = vec![0.0, 1.0, 2.0];
    let ys = vec![0.0, 1.0, 2.0];
    let mut u = Vec::new();
    let mut v = Vec::new();
    for &yy in &ys {
        for &xx in &xs {
            u.push(-yy + 1.0);
            v.push(xx - 1.0);
        }
    }
    fig.axes_mut(3).unwrap().add_series(SeriesSpec::StreamPlot {
        x: xs,
        y: ys,
        u,
        v,
        nrows: 3,
        ncols: 3,
        density: 0.4,
        color: None,
        colormap: Some("Plasma".into()),
        linewidth: 1.1,
        arrow_size: 4.5,
        alpha: 0.9,
        label: Some("Flow".into()),
        zorder: 1,
        vmin: None,
        vmax: None,
        linewidth_range: None,
        linewidth_field: None,
    });

    // 4: All 8 PatchSpec variants
    {
        let theme = fig.theme.clone();
        let ax4 = fig.axes_mut(4).unwrap();
        ax4.add_line(vec![0.0, 5.0], vec![0.0, 5.0], None, &theme);
        ax4.add_patch(PatchSpec::HLine {
            y: 2.5,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::BLACK,
            linewidth: 1.0,
            linestyle: LineStyle::Dashed,
            alpha: 0.8,
            label: Some("H".into()),
            zorder: None,
        });
        ax4.add_patch(PatchSpec::VLine {
            x: 2.5,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::BLACK,
            linewidth: 1.0,
            linestyle: LineStyle::Dotted,
            alpha: 0.8,
            label: Some("V".into()),
            zorder: None,
        });
        ax4.add_patch(PatchSpec::HSpan {
            ymin: 1.0,
            ymax: 2.0,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::rgb(0.2, 0.6, 0.9),
            alpha: 0.2,
            edgecolor: None,
            label: Some("HSpan".into()),
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: None,
        });
        ax4.add_patch(PatchSpec::VSpan {
            xmin: 1.0,
            xmax: 2.0,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::rgb(0.9, 0.6, 0.2),
            alpha: 0.2,
            edgecolor: None,
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: None,
        });
        ax4.add_patch(PatchSpec::Rect {
            x: 3.0,
            y: 3.0,
            width: 1.0,
            height: 1.0,
            facecolor: Color::rgb(0.3, 0.7, 0.4),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.7,
            alpha: 0.5,
            hatch: HatchPattern::None,
            zorder: None,
        });
        ax4.add_patch(PatchSpec::Circle {
            cx: 1.5,
            cy: 3.5,
            radius: 0.4,
            facecolor: Color::rgb(0.8, 0.3, 0.5),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.7,
            hatch: HatchPattern::None,
            zorder: None,
        });
        ax4.add_patch(PatchSpec::Polygon {
            points: vec![[3.5, 0.5], [4.5, 0.5], [4.0, 1.5]],
            facecolor: Color::rgb(0.6, 0.4, 0.8),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.7,
            hatch: HatchPattern::None,
            zorder: None,
            exclude_from_bounds: false,
        });
        ax4.add_patch(PatchSpec::Arrow {
            x: 4.0,
            y: 4.0,
            xytext: [2.0, 3.0],
            text: Some("Peak $\\Delta E$".into()),
            color: Color::BLACK,
            linewidth: 1.2,
            head_length: 5.0,
            head_width: 4.0,
            font_size: Some(8.5),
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

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    assert!(svg.contains("30.0%"));
    assert!(svg.contains("45.0%"));
    assert!(svg.contains("><tspan font-style=\"italic\">α</tspan></text>"));
    assert!(svg.contains("><tspan font-style=\"italic\">γ</tspan></text>"));
    assert!(svg.contains("Peak Δ<tspan font-style=\"italic\">E</tspan>"));
}

#[test]
fn hatch_patterns_all_seven_variants_on_series_and_patches() {
    use plotato_core::PatchSpec;

    let mut fig = FigureSpec::subplots(2, 2);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    // 0: Bar with Slash + BackSlash
    {
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.add_series(SeriesSpec::Bar {
            positions: vec![0.0, 1.0],
            heights: vec![2.0, 3.0],
            bottoms: None,
            width: 0.4,
            horizontal: false,
            color: Color::rgb(0.2, 0.5, 0.8),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.8,
            label: Some("SlashBar".into()),
            category_labels: None,
            hatch: HatchPattern::Slash,
            zorder: 1,
        });
        ax0.add_series(SeriesSpec::Bar {
            positions: vec![0.45, 1.45],
            heights: vec![2.5, 1.5],
            bottoms: None,
            width: 0.4,
            horizontal: false,
            color: Color::BLACK,
            edgecolor: None,
            edgewidth: 0.6,
            alpha: 1.0,
            label: Some("BackSlashBar".into()),
            category_labels: None,
            hatch: HatchPattern::BackSlash,
            zorder: 1,
        });
    }

    // 1: Histogram with Cross
    fig.axes_mut(1).unwrap().add_series(SeriesSpec::Histogram {
        values: vec![1.0, 1.5, 2.0, 2.1, 2.8, 3.2, 3.8],
        bins: 3,
        range: Some((1.0, 4.0)),
        density: false,
        cumulative: false,
        horizontal: false,
        color: Color::rgb(0.8, 0.4, 0.2),
        edgecolor: Some(Color::BLACK),
        alpha: 0.85,
        label: Some("CrossHist".into()),
        hatch: HatchPattern::Cross,
        zorder: 1,
    });

    // 2: BoxPlot with Plus + FillBetween with Horizontal
    {
        let ax2 = fig.axes_mut(2).unwrap();
        ax2.add_series(SeriesSpec::BoxPlot {
            groups: vec![BoxGroupData {
                label: Some("G1".into()),
                values: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            }],
            positions: vec![1.0],
            width: 0.5,
            horizontal: false,
            show_fliers: true,
            show_means: false,
            color: Color::rgb(0.2, 0.7, 0.5),
            edgecolor: Color::BLACK,
            alpha: 0.7,
            label: Some("PlusBox".into()),
            hatch: HatchPattern::Plus,
            zorder: 2,
        });
        ax2.add_series(SeriesSpec::FillBetween {
            x: vec![0.0, 1.0, 2.0],
            y1: vec![1.5, 2.0, 1.8],
            y2: vec![0.5, 0.8, 0.6],
            color: Color::rgb(0.5, 0.5, 0.8),
            alpha: 0.3,
            edgecolor: Some(Color::rgb(0.1, 0.2, 0.6)),
            edgewidth: 0.6,
            label: Some("HorizFill".into()),
            hatch: HatchPattern::Horizontal,
            zorder: 1,
        });
    }

    // 3: Patches Rect (Vertical), Circle (Dots), Polygon (Slash), HSpan (Cross), VSpan (Plus)
    {
        let ax3 = fig.axes_mut(3).unwrap();
        ax3.add_patch(PatchSpec::HSpan {
            ymin: 1.0,
            ymax: 2.0,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::rgb(0.9, 0.7, 0.3),
            alpha: 0.25,
            edgecolor: None,
            label: None,
            hatch: HatchPattern::Cross,
            linewidth: None,
            zorder: None,
        });
        ax3.add_patch(PatchSpec::VSpan {
            xmin: 1.0,
            xmax: 2.0,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::rgb(0.3, 0.7, 0.9),
            alpha: 0.25,
            edgecolor: None,
            label: None,
            hatch: HatchPattern::Plus,
            linewidth: None,
            zorder: None,
        });
        ax3.add_patch(PatchSpec::Rect {
            x: 0.5,
            y: 0.5,
            width: 1.5,
            height: 1.0,
            facecolor: Color::rgb(0.4, 0.8, 0.5),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.7,
            alpha: 0.8,
            hatch: HatchPattern::Vertical,
            zorder: None,
        });
        ax3.add_patch(PatchSpec::Circle {
            cx: 3.0,
            cy: 2.5,
            radius: 0.6,
            facecolor: Color::rgb(0.8, 0.3, 0.5),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.7,
            alpha: 0.8,
            hatch: HatchPattern::Dots,
            zorder: None,
        });
        ax3.add_patch(PatchSpec::Polygon {
            points: vec![[2.5, 0.5], [3.5, 0.5], [3.0, 1.5]],
            facecolor: Color::rgb(0.6, 0.4, 0.8),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.7,
            alpha: 0.8,
            hatch: HatchPattern::Slash,
            zorder: None,
            exclude_from_bounds: false,
        });
    }

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    for slug in [
        "hatch-slash-",
        "hatch-backslash-",
        "hatch-cross-",
        "hatch-plus-",
        "hatch-horiz-",
        "hatch-vert-",
        "hatch-dots-",
    ] {
        assert!(
            svg.contains(&format!("<pattern id=\"{slug}")),
            "missing {slug} pattern"
        );
        assert!(
            svg.contains(&format!("fill=\"url(#{slug}")),
            "missing {slug} usage"
        );
    }
}

#[test]
fn barbs_tricolor_and_tricontour_series() {
    let mut fig = FigureSpec::subplots(2, 2);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    // 0: Barbs covering calm (0kt), half (5kt), full (10kt), pennant (50kt), combo (65kt)
    fig.axes_mut(0).unwrap().add_series(SeriesSpec::Barbs {
        x: vec![0.0, 1.0, 2.0, 3.0, 4.0],
        y: vec![0.0, 1.0, 2.0, 3.0, 4.0],
        u: vec![0.0, 5.0, 0.0, 50.0, 65.0],
        v: vec![0.0, 0.0, 10.0, 0.0, 0.0],
        color: Color::rgb(0.1, 0.2, 0.4),
        length_pt: 14.0,
        linewidth: 0.9,
        alpha: 0.95,
        label: Some("Wind".into()),
        zorder: 1,
        increments: None,
        flip_barb: None,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
    });

    // 1: TriColor with Delaunay auto-triangulation + edgecolor
    fig.axes_mut(1).unwrap().add_series(SeriesSpec::TriColor {
        x: vec![0.0, 1.0, 0.0, 1.0, 0.5],
        y: vec![0.0, 0.0, 1.0, 1.0, 0.5],
        z: vec![0.0, 1.0, 1.5, 2.0, 3.0],
        triangles: None,
        colormap: "Viridis".into(),
        vmin: Some(0.0),
        vmax: Some(3.0),
        edgecolor: Some(Color::BLACK),
        edgewidth: 0.4,
        alpha: 0.9,
        label: Some("TriDelaunay".into()),
        zorder: 1,
    });

    // 2: TriContour filled = true
    fig.axes_mut(2).unwrap().add_series(SeriesSpec::TriContour {
        x: vec![0.0, 1.0, 0.0, 1.0, 0.5],
        y: vec![0.0, 0.0, 1.0, 1.0, 0.5],
        z: vec![0.0, 1.0, 1.0, 2.0, 1.5],
        triangles: Some(vec![[0, 1, 4], [1, 3, 4], [3, 2, 4], [2, 0, 4]]),
        levels: vec![0.0, 0.5, 1.0, 1.5, 2.0],
        filled: true,
        colormap: "Fire".into(),
        vmin: Some(0.0),
        vmax: Some(2.0),
        linewidth: 1.0,
        alpha: 0.9,
        label: Some("TriFilled".into()),
        zorder: 1,
    });

    // 3: TriContour filled = false (lines)
    fig.axes_mut(3).unwrap().add_series(SeriesSpec::TriContour {
        x: vec![0.0, 1.0, 0.0, 1.0, 0.5],
        y: vec![0.0, 0.0, 1.0, 1.0, 0.5],
        z: vec![0.0, 1.0, 1.0, 2.0, 1.5],
        triangles: None,
        levels: vec![0.5, 1.0, 1.5],
        filled: false,
        colormap: "Plasma".into(),
        vmin: Some(0.0),
        vmax: Some(2.0),
        linewidth: 1.2,
        alpha: 1.0,
        label: Some("TriLines".into()),
        zorder: 1,
    });

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    // Calm circle + pennant polygons + crispEdges bands + contour polylines
    assert!(svg.contains("<circle "));
    assert!(svg.contains("<polygon points="));
    assert!(svg.contains("shape-rendering=\"crispEdges\""));
    assert!(svg.contains("stroke-width=\"1.20\""));
}

#[test]
fn contourf_extend_modes_cartesian_geo_and_polar_svg() {
    use plotato_core::ColorbarExtend;
    use plotato_geo::GeoProjection;
    use std::f64::consts::TAU;

    let make_z = |nr: usize, nc: usize| -> Vec<f64> {
        let mut z = Vec::with_capacity(nr * nc);
        let denom = (nr * nc - 1) as f64;
        for r in 0..nr {
            for c in 0..nc {
                z.push(-1.0 + (r * nc + c) as f64 * (3.0 / denom));
            }
        }
        z
    };
    let levels = vec![0.25, 0.5, 0.75];

    let check_extend =
        |svg: &str, cmap: &plotato_style::Colormap, extend: ColorbarExtend, tag: &str| {
            let under_hex = format!("fill=\"{}\"", cmap.sample(0.0).to_svg_rgb());
            let over_hex = format!("fill=\"{}\"", cmap.sample(1.0).to_svg_rgb());
            let inner_lo_hex = format!("fill=\"{}\"", cmap.sample(0.25).to_svg_rgb());
            let inner_hi_hex = format!("fill=\"{}\"", cmap.sample(0.75).to_svg_rgb());
            assert!(
                svg.contains(&inner_lo_hex) && svg.contains(&inner_hi_hex),
                "{tag} ({extend:?}): expected inner contour bands"
            );
            let expect_under = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
            let expect_over = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
            assert_eq!(
                svg.contains(&under_hex),
                expect_under,
                "{tag} ({extend:?}): under-range band mismatch"
            );
            assert_eq!(
                svg.contains(&over_hex),
                expect_over,
                "{tag} ({extend:?}): over-range band mismatch"
            );
        };

    for extend in [
        ColorbarExtend::Neither,
        ColorbarExtend::Min,
        ColorbarExtend::Max,
        ColorbarExtend::Both,
    ] {
        // 1. Cartesian
        let mut fig_cart = FigureSpec::subplots(1, 1);
        fig_cart.axes[0].add_series(SeriesSpec::Contour {
            x: vec![0.0, 1.0, 2.0, 3.0],
            y: vec![0.0, 1.0, 2.0, 3.0],
            z: make_z(4, 4),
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
        let cmap = fig_cart.resolve_colormap("Viridis").unwrap();
        let svg_cart = render_svg(&fig_cart).unwrap();
        assert_valid_svg_xml(&svg_cart);
        check_extend(&svg_cart, &cmap, extend, "cartesian");

        // 2. Geo
        let mut fig_geo = FigureSpec::subplots(1, 1);
        fig_geo.axes[0].projection = AxesProjection::Geo {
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
        fig_geo.axes[0].add_series(SeriesSpec::Contour {
            x: vec![-90.0, -30.0, 30.0, 90.0],
            y: vec![-45.0, -15.0, 15.0, 45.0],
            z: make_z(4, 4),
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
        let svg_geo = render_svg(&fig_geo).unwrap();
        assert_valid_svg_xml(&svg_geo);
        check_extend(&svg_geo, &cmap, extend, "geo");

        // 3. Polar
        let n_th = 8usize;
        let n_r = 4usize;
        let thetas: Vec<f64> = (0..n_th)
            .map(|i| TAU * i as f64 / (n_th - 1) as f64)
            .collect();
        let rs: Vec<f64> = (0..n_r).map(|j| 0.5 + j as f64 * 0.5).collect();
        let mut fig_polar = FigureSpec::subplots(1, 1);
        fig_polar.axes[0].projection = AxesProjection::Polar;
        fig_polar.axes[0].add_series(SeriesSpec::Contour {
            x: thetas,
            y: rs,
            z: make_z(n_r, n_th),
            nrows: n_r,
            ncols: n_th,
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
        let svg_polar = render_svg(&fig_polar).unwrap();
        assert_valid_svg_xml(&svg_polar);
        check_extend(&svg_polar, &cmap, extend, "polar");
    }
}

#[test]
fn new_matplotlib_markers_and_filled_x_white_fill_black_edge_render_in_svg() {
    let mut fig = FigureSpec::subplots(1, 1);
    let shapes = [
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
    for (i, shape) in shapes.iter().enumerate() {
        fig.axes[0].add_series(SeriesSpec::Scatter {
            x: vec![i as f64],
            y: vec![1.0],
            sizes: vec![64.0],
            color: Color::WHITE,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: *shape,
            edgecolor: Some(Color::BLACK),
            edgewidth: 1.0,
            alpha: 1.0,
            label: None,
            zorder: 0,
            source_len: None,
            source_indices: None,
        });
    }
    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    // XFilled with white fill + black edge must render a polygon with both white fill and black stroke
    assert!(
        svg.contains("fill=\"#ffffff\" stroke=\"#000000\" stroke-width=\"1.00\""),
        "expected filled marker with white fill and black edge stroke in SVG"
    );
}

#[test]
fn errorbar_nan_one_sided_arm_draws_only_finite_arm_and_cap() {
    let make_fig = |yerr: Option<Vec<f64>>, yerr_low: Option<Vec<f64>>| {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].config.xlim = Some((0.0, 2.0));
        fig.axes[0].config.ylim = Some((4.0, 6.0));
        fig.axes[0].series.push(SeriesSpec::ErrorBar {
            x: vec![1.0],
            y: vec![5.0],
            xerr: None,
            yerr,
            xerr_low: None,
            yerr_low,
            color: Color::BLACK,
            ecolor: Some(Color::from_hex("#cc3300").unwrap()),
            linewidth: 0.0,
            elinewidth: Some(1.0),
            capsize: 4.0,
            capthick: Some(1.0),
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        fig
    };
    let count_red_lines = |svg: &str| -> usize {
        svg.lines()
            .filter(|l| l.contains("<line ") && l.contains("stroke=\"#cc3300\""))
            .count()
    };

    // Symmetric (yerr_low=None): 1 stem + 2 caps = 3 lines
    let svg_sym = render_svg(&make_fig(Some(vec![0.4]), None)).unwrap();
    assert_eq!(count_red_lines(&svg_sym), 3);

    // Upper-only (yerr=[0.4], yerr_low=[NaN]): 1 upper stem + 1 upper cap = 2 lines
    let svg_up = render_svg(&make_fig(Some(vec![0.4]), Some(vec![f64::NAN]))).unwrap();
    assert_eq!(
        count_red_lines(&svg_up),
        2,
        "upper-only NaN errorbar must draw only 1 stem + 1 upper cap"
    );

    // Lower-only (yerr=[NaN], yerr_low=[0.2]): 1 lower stem + 1 lower cap = 2 lines
    let svg_dn = render_svg(&make_fig(Some(vec![f64::NAN]), Some(vec![0.2]))).unwrap();
    assert_eq!(
        count_red_lines(&svg_dn),
        2,
        "lower-only NaN errorbar must draw only 1 stem + 1 lower cap"
    );
}
