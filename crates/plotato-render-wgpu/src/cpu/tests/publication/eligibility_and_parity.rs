use super::*;

#[test]
fn cpu_direct_publication_features_eligibility_and_parity() {
    use plotato_core::{AnnotationSpec, AxesSpec, GridCell, PatchSpec, SpineOffset, TwinKind};
    use plotato_style::{FontWeight, HatchPattern, LineStyle, TextAlign, TextVAlign};

    let dpi = 150.0;

    // 1. Rich 2D mathtext + multi-line titles/labels/legend/colorbar/suptitle
    let mut fig_rich = FigureSpec::subplots(1, 1)
        .with_size_in(5.5, 4.0)
        .with_suptitle(r"Rich Mathtext: $\alpha + \sqrt{x^2 + y^2}$");
    let xs: Vec<f64> = (0..60).map(|i| i as f64 * 0.1).collect();
    let ys: Vec<f64> = xs
        .iter()
        .map(|&x| (x * 1.5).sin() * (-0.15 * x).exp())
        .collect();
    fig_rich
        .add_line(0, xs.clone(), ys.clone(), Some(r"$e^{-0.15t}\sin(1.5t)$"))
        .unwrap();
    {
        let ax = fig_rich.axes_mut(0).unwrap();
        ax.set_title("Line 1: Damped Wave\n$\\frac{d\\Phi}{dt} = -\\gamma \\Phi$")
            .set_xlabel("Time ($t$)\n[seconds]")
            .set_ylabel(r"Amplitude ($\overline{A} + \sqrt{x^2 + y^2}$)");
        ax.config.tick_rotation_x = -30.0;
        ax.config.tick_rotation_y = 15.0;
    }
    fig_rich.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);
    assert_direct_matches_svg_fallback("rich_mathtext_multiline_rotated", &fig_rich, dpi, 0.95);

    // 2. Annotations (plain data, axes fraction, figure fraction, rounded bbox + arrow, rotated + multiline)
    let mut fig_ann = FigureSpec::subplots(1, 1).with_size_in(5.5, 4.0);
    fig_ann
        .add_line(0, xs.clone(), ys.clone(), Some("Signal"))
        .unwrap();
    {
        let ax = fig_ann.axes_mut(0).unwrap();
        ax.set_title("Annotations & BBox Arrows")
            .set_xlabel("Time ($t$)")
            .set_ylabel("Signal ($y_t$)");
        // Plain data-coord annotation
        ax.add_annotation(AnnotationSpec {
            text: "Peak".into(),
            x: 1.05,
            y: 0.92,
            color: Some(Color::from_hex("#1f2937").unwrap()),
            font_size: Some(9.0),
            align: TextAlign::Center,
            valign: TextVAlign::Bottom,
            font_weight: FontWeight::Bold,
            linespacing: None,
            in_axes_fraction: false,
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
        // Rounded bbox + arrow pair (matching ax.annotate(..., bbox=..., arrowprops=...))
        ax.add_patch(PatchSpec::Arrow {
            x: 1.05,
            y: 0.85,
            xytext: [2.8, 0.72],
            text: None,
            color: Color::from_hex("#b91c1c").unwrap(),
            linewidth: 1.2,
            head_length: 6.0,
            head_width: 4.5,
            font_size: Some(8.5),
            clip_text: Some("Resonance\n$\\omega_0 = 1.5$".into()),
            clip_ha: Some(TextAlign::Left),
            clip_va: Some(TextVAlign::Center),
            clip_pad_pt: Some(3.0),
            clip_rotation_deg: None,
            clip_bold: false,
            clip_italic: false,
            clip_linespacing: None,
            zorder: None,
        });
        ax.add_annotation(AnnotationSpec {
            text: "Resonance\n$\\omega_0 = 1.5$".into(),
            x: 2.8,
            y: 0.72,
            color: Some(Color::from_hex("#7f1d1d").unwrap()),
            font_size: Some(8.5),
            align: TextAlign::Left,
            valign: TextVAlign::Center,
            font_weight: FontWeight::Normal,
            linespacing: Some(1.25),
            in_axes_fraction: false,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: Some(Color::rgba(1.0, 0.97, 0.88, 0.92)),
            bbox_edgecolor: Some(Color::from_hex("#b91c1c").unwrap()),
            bbox_pad: 3.0,
            bbox_radius_pt: Some(4.0),
            bbox_linewidth: Some(0.9),
            italic: false,
            clip_on: None,
            font_family: None,
        });
        // Axes-fraction rotated bbox annotation
        ax.add_annotation(AnnotationSpec {
            text: "Axes Frac".into(),
            x: 0.78,
            y: 0.18,
            color: Some(Color::from_hex("#1e3a8a").unwrap()),
            font_size: Some(8.0),
            align: TextAlign::Center,
            valign: TextVAlign::Center,
            font_weight: FontWeight::Normal,
            linespacing: None,
            in_axes_fraction: true,
            rotation_deg: -15.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: Some(Color::rgba(0.9, 0.95, 1.0, 0.9)),
            bbox_edgecolor: Some(Color::from_hex("#1e3a8a").unwrap()),
            bbox_pad: 2.5,
            bbox_radius_pt: Some(0.0),
            bbox_linewidth: Some(0.8),
            italic: false,
            clip_on: None,
            font_family: None,
        });
    }
    // Figure-fraction annotation
    fig_ann.annotations.push(AnnotationSpec {
        text: "Fig Note: $N = 60$".into(),
        x: 0.04,
        y: 0.96,
        color: Some(Color::from_hex("#374151").unwrap()),
        font_size: Some(8.0),
        align: TextAlign::Left,
        valign: TextVAlign::Top,
        font_weight: FontWeight::Normal,
        linespacing: None,
        in_axes_fraction: false,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: Some(Color::rgba(0.96, 0.96, 0.96, 0.9)),
        bbox_edgecolor: Some(Color::from_hex("#9ca3af").unwrap()),
        bbox_pad: 2.0,
        bbox_radius_pt: Some(2.0),
        bbox_linewidth: Some(0.6),
        italic: false,
        clip_on: None,
        font_family: None,
    });
    assert_direct_matches_svg_fallback("annotations_bbox_arrows", &fig_ann, dpi, 0.95);

    // 3. Patches (HLine, VLine, HSpan, VSpan, Rect, Circle, Polygon, Arrow) + QuadMesh zorder
    let mut fig_patches = FigureSpec::subplots(1, 1).with_size_in(5.5, 4.0);
    {
        let ax = fig_patches.axes_mut(0).unwrap();
        ax.set_xlim(0.0, 10.0)
            .set_ylim(0.0, 5.0)
            .set_title("Patches & QuadMesh Zorder");
        ax.add_series(SeriesSpec::QuadMesh {
            x_edges: vec![0.0, 2.5, 5.0, 7.5, 10.0],
            y_edges: vec![0.0, 1.25, 2.5, 3.75, 5.0],
            z: (0..16).map(|i| i as f64).collect(),
            nrows: 4,
            ncols: 4,
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(15.0),
            alpha: 0.45,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: 0,
        });
        // Default HLine/VLine must draw ABOVE QuadMesh (zorder <= 1 bg raster)
        ax.add_patch(PatchSpec::HLine {
            y: 2.5,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::from_hex("#dc2626").unwrap(),
            linewidth: 1.8,
            linestyle: LineStyle::Dashed,
            alpha: 0.95,
            label: Some("Threshold".into()),
            zorder: None,
            dash_pattern: None,
            dash_offset: None,
        });
        ax.add_patch(PatchSpec::VLine {
            x: 5.0,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::from_hex("#1d4ed8").unwrap(),
            linewidth: 1.5,
            linestyle: LineStyle::Dotted,
            alpha: 0.9,
            label: None,
            zorder: Some(3),
            dash_pattern: None,
            dash_offset: None,
        });
        ax.add_patch(PatchSpec::HSpan {
            ymin: 0.5,
            ymax: 1.5,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::from_hex("#f59e0b").unwrap(),
            alpha: 0.25,
            edgecolor: Some(Color::from_hex("#b45309").unwrap()),
            label: None,
            hatch: HatchPattern::None,
            linewidth: Some(0.8),
            zorder: Some(2),
        });
        ax.add_patch(PatchSpec::VSpan {
            xmin: 7.0,
            xmax: 9.0,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::from_hex("#10b981").unwrap(),
            alpha: 0.25,
            edgecolor: None,
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Rect {
            x: 1.0,
            y: 3.0,
            width: 2.0,
            height: 1.2,
            facecolor: Color::from_hex("#93c5fd").unwrap(),
            edgecolor: Some(Color::from_hex("#1e40af").unwrap()),
            edgewidth: 1.2,
            alpha: 0.75,
            hatch: HatchPattern::None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Circle {
            cx: 4.0,
            cy: 3.5,
            radius: 0.7,
            facecolor: Color::from_hex("#fca5a5").unwrap(),
            edgecolor: Some(Color::from_hex("#991b1b").unwrap()),
            edgewidth: 1.1,
            alpha: 0.75,
            hatch: HatchPattern::None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Polygon {
            points: vec![[6.0, 2.8], [7.2, 4.4], [8.4, 3.1]],
            facecolor: Color::from_hex("#c4b5fd").unwrap(),
            edgecolor: Some(Color::from_hex("#5b21b6").unwrap()),
            edgewidth: 1.0,
            alpha: 0.8,
            hatch: HatchPattern::None,
            zorder: None,
            exclude_from_bounds: false,
        });
        ax.add_patch(PatchSpec::Arrow {
            x: 4.0,
            y: 3.5,
            xytext: [2.0, 1.8],
            text: Some("Center".into()),
            color: Color::from_hex("#111827").unwrap(),
            linewidth: 1.2,
            head_length: 6.0,
            head_width: 4.5,
            font_size: Some(8.5),
            clip_text: None,
            clip_ha: None,
            clip_va: None,
            clip_pad_pt: None,
            clip_rotation_deg: None,
            clip_bold: false,
            clip_italic: false,
            clip_linespacing: None,
            zorder: None,
        });
    }
    assert_direct_matches_svg_fallback("patches_and_quadmesh_zorder", &fig_patches, dpi, 0.95);

    // 4. Twin axes: twin_x + twin_y + extra_twins
    let mut fig_twins = FigureSpec::subplots(1, 1).with_size_in(6.0, 4.2);
    let theme = fig_twins.theme.clone();
    fig_twins
        .add_line(0, xs.clone(), ys.clone(), Some("Host"))
        .unwrap();
    {
        let ax = fig_twins.axes_mut(0).unwrap();
        ax.set_title("TwinX + TwinY + ExtraTwin")
            .set_xlabel("Time ($t$)")
            .set_ylabel("Primary ($y_1$)");
        ax.config.y_color = Some(Color::from_hex("#1f77b4").unwrap());

        let mut tx = AxesSpec::new(
            10,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        tx.twin_kind = Some(TwinKind::TwinX);
        tx.config.y_color = Some(Color::from_hex("#d62728").unwrap());
        tx.set_ylabel("Secondary ($y_2$)");
        tx.add_line(
            xs.clone(),
            xs.iter().map(|&x| 100.0 + 20.0 * x).collect(),
            Some("TwinX"),
            &theme,
        );
        tx.add_annotation(AnnotationSpec {
            text: "TwinX note".into(),
            x: 3.0,
            y: 175.0,
            color: Some(Color::from_hex("#d62728").unwrap()),
            font_size: Some(8.0),
            align: TextAlign::Center,
            valign: TextVAlign::Center,
            font_weight: FontWeight::Normal,
            linespacing: None,
            in_axes_fraction: false,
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
        ax.twin_x = Some(Box::new(tx));

        let mut ty = AxesSpec::new(
            11,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        ty.twin_kind = Some(TwinKind::TwinY);
        ty.config.x_color = Some(Color::from_hex("#2ca02c").unwrap());
        ty.set_xlabel("Top Axis ($\\tau$)");
        ty.set_xlim(0.0, 12.0);
        ax.twin_y = Some(Box::new(ty));

        let mut ex = AxesSpec::new(
            12,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        ex.twin_kind = Some(TwinKind::TwinX);
        ex.config.y_color = Some(Color::from_hex("#9467bd").unwrap());
        ex.config.spine_offsets.push(SpineOffset {
            side: Side::Right,
            axes_frac: None,
            outward_pt: Some(42.0),
        });
        ex.set_ylabel("Extra ($y_3$)");
        ex.add_scatter(
            vec![0.5, 2.0, 3.5, 5.0],
            vec![5.0, 15.0, 10.0, 22.0],
            Some("Extra"),
            &theme,
        );
        ax.extra_twins.push(ex);
    }
    assert_direct_matches_svg_fallback("twins_x_y_extra", &fig_twins, dpi, 0.95);

    // 5. Edge cases: explicit non-default font stack + clipped margin annotation + NaN patches
    let mut fig_edge = FigureSpec::subplots(1, 1).with_size_in(5.5, 4.0);
    fig_edge.theme.font_families = vec!["Arial".into(), "DejaVu Sans Mono".into()];
    fig_edge
        .add_line(
            0,
            vec![0.0, 1.0, 2.0, 3.0],
            vec![1.0, 2.0, 1.5, 2.5],
            Some("Mono"),
        )
        .unwrap();
    {
        let ax = fig_edge.axes_mut(0).unwrap();
        ax.set_title("Font Stack & NaN Patches")
            .set_xlabel("Index ($i$)")
            .set_ylabel("Value ($v$)");
        // Clipped / out-of-plot-box arrow + margin annotation
        ax.add_patch(PatchSpec::Arrow {
            x: 2.5,
            y: 2.2,
            xytext: [4.0, 3.5],
            text: None,
            color: Color::from_hex("#111827").unwrap(),
            linewidth: 1.0,
            head_length: 5.0,
            head_width: 4.0,
            font_size: None,
            clip_text: None,
            clip_ha: None,
            clip_va: None,
            clip_pad_pt: None,
            clip_rotation_deg: None,
            clip_bold: false,
            clip_italic: false,
            clip_linespacing: None,
            zorder: None,
        });
        ax.add_annotation(AnnotationSpec {
            text: "Margin".into(),
            x: 1.02,
            y: 0.5,
            color: Some(Color::BLACK),
            font_size: Some(8.0),
            align: TextAlign::Left,
            valign: TextVAlign::Center,
            font_weight: FontWeight::Normal,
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
        // NaN patch coordinates must be silently skipped without panicking
        ax.add_patch(PatchSpec::HLine {
            y: f64::NAN,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::BLACK,
            linewidth: 1.0,
            linestyle: LineStyle::Solid,
            alpha: 1.0,
            label: None,
            zorder: None,
            dash_pattern: None,
            dash_offset: None,
        });
        ax.add_patch(PatchSpec::VLine {
            x: f64::NAN,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::BLACK,
            linewidth: 1.0,
            linestyle: LineStyle::Solid,
            alpha: 1.0,
            label: None,
            zorder: None,
            dash_pattern: None,
            dash_offset: None,
        });
        ax.add_patch(PatchSpec::HSpan {
            ymin: f64::NAN,
            ymax: 2.0,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::BLACK,
            alpha: 0.3,
            edgecolor: None,
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Rect {
            x: f64::NAN,
            y: 1.0,
            width: 1.0,
            height: 1.0,
            facecolor: Color::BLACK,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            hatch: HatchPattern::None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Polygon {
            points: vec![[f64::NAN, 1.0], [1.0, 2.0]],
            facecolor: Color::BLACK,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            hatch: HatchPattern::None,
            zorder: None,
            exclude_from_bounds: false,
        });
        ax.add_patch(PatchSpec::Arrow {
            x: f64::NAN,
            y: 1.0,
            xytext: [1.0, 1.0],
            text: Some("Skipped".into()),
            color: Color::BLACK,
            linewidth: 1.0,
            head_length: 5.0,
            head_width: 4.0,
            font_size: None,
            clip_text: None,
            clip_ha: None,
            clip_va: None,
            clip_pad_pt: None,
            clip_rotation_deg: None,
            clip_bold: false,
            clip_italic: false,
            clip_linespacing: None,
            zorder: None,
        });
    }
    assert_direct_matches_svg_fallback("font_stack_clipped_nan_patches", &fig_edge, dpi, 0.95);

    // 6. Full combined publication figure: 2-series line + scatter + twinx + axhline + axvspan
    //    + rounded-bbox arrow annotation + rich mathtext title/ylabel + legend + inner abc
    let fig_pub = make_publication_benchmark_figure();
    assert_direct_matches_svg_fallback("full_publication_figure", &fig_pub, dpi, 0.95);
}
