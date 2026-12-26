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

#[test]
fn cpu_direct_wave2_audit_fixes_all_6_regressions() {
    use plotato_core::{AnnotationSpec, AxesSpec, GridCell, PatchSpec, ScaleKind, TwinKind};
    use plotato_style::{
        FontWeight, HatchPattern, LineStyle, SpineVisibility, TextAlign, TextVAlign,
    };

    let dpi = 144.0;
    let red = Color::from_hex("#ff0000").unwrap();
    let blue = Color::from_hex("#0000ff").unwrap();

    let make_bare_axes = || -> FigureSpec {
        let mut fig = FigureSpec::subplots(1, 1).with_size_in(5.0, 3.0);
        let ax = fig.axes_mut(0).unwrap();
        ax.set_xlim(0.0, 1.0).set_ylim(0.0, 1.0);
        ax.config.grid_x = Some(false);
        ax.config.grid_y = Some(false);
        ax.config.spines = Some(SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        });
        ax.config.xtick_label_loc = Some(plotato_core::TickLoc::Neither);
        ax.config.ytick_label_loc = Some(plotato_core::TickLoc::Neither);
        ax.config.xtick_loc = Some(plotato_core::TickLoc::Neither);
        ax.config.ytick_loc = Some(plotato_core::TickLoc::Neither);
        fig
    };

    let bbox_of =
        |img: &RgbaImage, pred: fn(u8, u8, u8) -> bool| -> Option<(u32, u32, u32, u32, usize)> {
            let mut min_x = u32::MAX;
            let mut min_y = u32::MAX;
            let mut max_x = 0u32;
            let mut max_y = 0u32;
            let mut count = 0usize;
            for y in 0..img.height {
                for x in 0..img.width {
                    let i = ((y * img.width + x) * 4) as usize;
                    if pred(img.pixels[i], img.pixels[i + 1], img.pixels[i + 2]) {
                        min_x = min_x.min(x);
                        min_y = min_y.min(y);
                        max_x = max_x.max(x);
                        max_y = max_y.max(y);
                        count += 1;
                    }
                }
            }
            if count > 0 {
                Some((min_x, min_y, max_x, max_y, count))
            } else {
                None
            }
        };
    let is_red =
        |r: u8, g: u8, b: u8| r > 150 && (r as i16 - g as i16) > 60 && (r as i16 - b as i16) > 60;
    let is_blue =
        |r: u8, g: u8, b: u8| b > 150 && (b as i16 - r as i16) > 60 && (b as i16 - g as i16) > 60;

    // --- Audit #1: Arrow patch inline label must clip strictly to plot_box ---
    {
        let mut fig = FigureSpec::subplots(1, 1).with_size_in(5.0, 3.0);
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.set_xlim(0.0, 1.0)
                .set_ylim(0.0, 1.0)
                .set_xlabel("Energy")
                .set_ylabel("Absorption");
            ax.config.grid_x = Some(false);
            ax.add_patch(PatchSpec::Arrow {
                x: 0.5,
                y: 0.5,
                xytext: [0.02, 0.5],
                text: Some("IDENTITY".into()),
                color: red,
                linewidth: 2.0,
                head_length: 6.0,
                head_width: 4.5,
                font_size: Some(15.0),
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
        let layout = solve_layout(&fig).unwrap();
        assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));
        let direct = crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap();
        let fallback = render_rgba_cpu_svg_fallback(&fig, &layout, dpi).unwrap();
        let pb = layout.axes[0].plot_box;
        let sx = direct.width as f64 / layout.figure_width_pt;
        let pb_left_px = (pb.x * sx).floor() as u32;
        let escaped_direct = count_red_pixels_in_rect(&direct, 0, 0, pb_left_px, direct.height);
        let escaped_svg = count_red_pixels_in_rect(&fallback, 0, 0, pb_left_px, fallback.height);
        assert_eq!(
            escaped_direct, 0,
            "Audit #1: arrow label escaped plot_box left edge on CPU ({escaped_direct} px)"
        );
        assert_eq!(
            escaped_svg, 0,
            "Audit #1: arrow label escaped plot_box left edge on SVG ({escaped_svg} px)"
        );
        let inside_direct =
            count_red_pixels_in_rect(&direct, pb_left_px, 0, direct.width, direct.height);
        assert!(
            inside_direct > 100,
            "Audit #1: expected visible red arrow inside plot_box, got {inside_direct}"
        );

        // Plain annotation extending into left margin must remain UNCLIPPED
        let mut fig_margin = FigureSpec::subplots(1, 1).with_size_in(5.0, 3.0);
        {
            let ax = fig_margin.axes_mut(0).unwrap();
            ax.set_xlim(0.0, 1.0)
                .set_ylim(0.0, 1.0)
                .set_ylabel("Absorption");
            ax.add_annotation(AnnotationSpec {
                text: "MARGIN".into(),
                x: 0.0,
                y: 0.5,
                color: Some(red),
                font_size: Some(14.0),
                align: TextAlign::Right,
                valign: TextVAlign::Center,
                font_weight: FontWeight::Bold,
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
        let lm = solve_layout(&fig_margin).unwrap();
        let img_m = crate::cpu_direct::render_rgba_cpu_direct(&fig_margin, &lm, dpi).unwrap();
        let pb_m_left =
            (lm.axes[0].plot_box.x * (img_m.width as f64 / lm.figure_width_pt)).floor() as u32;
        let margin_red = count_red_pixels_in_rect(&img_m, 0, 0, pb_m_left, img_m.height);
        assert!(
            margin_red > 40,
            "Audit #1: plain margin annotation must stay unclipped (got {margin_red} red px)"
        );
    }

    // --- Audit #2: Later opaque annotation box must strictly occlude earlier text ---
    {
        let mut fig = make_bare_axes();
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.add_annotation(AnnotationSpec {
                text: "AAAA".into(),
                x: 0.5,
                y: 0.5,
                color: Some(red),
                font_size: Some(20.0),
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
            });
            ax.add_annotation(AnnotationSpec {
                text: "BBBBBB".into(),
                x: 0.5,
                y: 0.5,
                color: Some(blue),
                font_size: Some(24.0),
                align: TextAlign::Center,
                valign: TextVAlign::Center,
                font_weight: FontWeight::Normal,
                linespacing: None,
                in_axes_fraction: false,
                rotation_deg: 0.0,
                border_color: None,
                border_width: 0.0,
                bbox_facecolor: Some(Color::WHITE),
                bbox_edgecolor: Some(Color::BLACK),
                bbox_pad: 5.0,
                bbox_radius_pt: None,
                bbox_linewidth: Some(1.0),
                italic: false,
                clip_on: None,
            });
        }
        let layout = solve_layout(&fig).unwrap();
        assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));
        let direct = crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap();
        let fallback = render_rgba_cpu_svg_fallback(&fig, &layout, dpi).unwrap();
        assert_eq!(
            bbox_of(&direct, is_red).map(|b| b.4).unwrap_or(0),
            0,
            "Audit #2: earlier red text bled through later opaque white bbox on CPU"
        );
        assert_eq!(
            bbox_of(&fallback, is_red).map(|b| b.4).unwrap_or(0),
            0,
            "Audit #2: earlier red text bled through later opaque white bbox on SVG"
        );
        assert!(bbox_of(&direct, is_blue).map(|b| b.4).unwrap_or(0) > 100);
    }

    // --- Audit #3: Twin explicit zorder ref patches + default hline over twin raster ---
    {
        let mut fig = make_bare_axes();
        let theme = fig.theme.clone();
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
        tx.set_ylim(0.0, 1.0);
        tx.config.spines = Some(SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        });
        tx.config.ytick_label_loc = Some(plotato_core::TickLoc::Neither);
        tx.config.ytick_loc = Some(plotato_core::TickLoc::Neither);
        tx.add_line(vec![0.0, 1.0], vec![0.0, 1.0], None, &theme);
        tx.add_patch(PatchSpec::HLine {
            y: 0.5,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: red,
            linewidth: 3.0,
            linestyle: LineStyle::Solid,
            alpha: 1.0,
            label: None,
            zorder: Some(5),
        });
        tx.add_patch(PatchSpec::VSpan {
            xmin: 0.12,
            xmax: 0.22,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: blue,
            alpha: 1.0,
            edgecolor: None,
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: Some(5),
        });
        fig.axes_mut(0).unwrap().twin_x = Some(Box::new(tx));

        let layout = solve_layout(&fig).unwrap();
        assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));
        let direct = crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap();
        let fallback = render_rgba_cpu_svg_fallback(&fig, &layout, dpi).unwrap();
        assert!(
            bbox_of(&direct, is_red).map(|b| b.4).unwrap_or(0) > 200,
            "Audit #3a: twin zorder=5 hline missing on CPU"
        );
        assert!(
            bbox_of(&direct, is_blue).map(|b| b.4).unwrap_or(0) > 500,
            "Audit #3a: twin zorder=5 vspan missing on CPU"
        );
        assert!(
            bbox_of(&fallback, is_red).map(|b| b.4).unwrap_or(0) > 200,
            "Audit #3a: twin zorder=5 hline missing on SVG"
        );
        assert!(
            bbox_of(&fallback, is_blue).map(|b| b.4).unwrap_or(0) > 500,
            "Audit #3a: twin zorder=5 vspan missing on SVG"
        );

        // Case 3b: default hline over twin Image raster
        let mut fig_img = make_bare_axes();
        let mut tx_img = AxesSpec::new(
            11,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        tx_img.twin_kind = Some(TwinKind::TwinX);
        tx_img.set_ylim(0.0, 1.0);
        tx_img.config.spines = Some(SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        });
        tx_img.config.ytick_label_loc = Some(plotato_core::TickLoc::Neither);
        tx_img.config.ytick_loc = Some(plotato_core::TickLoc::Neither);
        tx_img.add_series(SeriesSpec::Image {
            data: (0..25).map(|i| i as f64).collect(),
            nrows: 5,
            ncols: 5,
            extent: Some([0.0, 1.0, 0.0, 1.0]),
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(24.0),
            origin_lower: true,
            interpolation: plotato_core::Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        tx_img.add_patch(PatchSpec::HLine {
            y: 0.5,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: red,
            linewidth: 3.0,
            linestyle: LineStyle::Solid,
            alpha: 1.0,
            label: None,
            zorder: None,
        });
        fig_img.axes_mut(0).unwrap().twin_x = Some(Box::new(tx_img));
        let l_img = solve_layout(&fig_img).unwrap();
        let d_img = crate::cpu_direct::render_rgba_cpu_direct(&fig_img, &l_img, dpi).unwrap();
        let s_img = render_rgba_cpu_svg_fallback(&fig_img, &l_img, dpi).unwrap();
        assert!(
            bbox_of(&d_img, is_red).map(|b| b.4).unwrap_or(0) > 200,
            "Audit #3b: twin default hline hidden under Image on CPU"
        );
        assert!(
            bbox_of(&s_img, is_red).map(|b| b.4).unwrap_or(0) > 200,
            "Audit #3b: twin default hline hidden under Image on SVG"
        );
    }

    // --- Audit #4: Twin annotations use combined host+twin shared-axis transform ---
    for (case_name, xscale, xlim, invert_x, yscale, ylim, is_twin_y, data_pt, text_pt) in [
        (
            "log_shared_x",
            ScaleKind::Log { base: 10.0 },
            (1.0, 100.0),
            false,
            ScaleKind::Linear,
            (0.0, 1.0),
            false,
            (10.0, 0.5),
            (10.0, 0.6),
        ),
        (
            "invert_shared_x",
            ScaleKind::Linear,
            (0.0, 10.0),
            true,
            ScaleKind::Linear,
            (0.0, 1.0),
            false,
            (1.0, 0.5),
            (1.0, 0.6),
        ),
        (
            "symlog_shared_y",
            ScaleKind::Linear,
            (0.0, 1.0),
            false,
            ScaleKind::Symlog {
                linthresh: 1.0,
                linscale: 1.0,
                base: 10.0,
            },
            (-100.0, 100.0),
            true,
            (0.5, 10.0),
            (0.6, 10.0),
        ),
    ] {
        let mut fig = make_bare_axes();
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.config.xscale = xscale;
            ax.config.yscale = yscale;
            ax.set_xlim(xlim.0, xlim.1).set_ylim(ylim.0, ylim.1);
            ax.config.invert_x = invert_x;
        }
        let mut twin = AxesSpec::new(
            20,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        twin.config.spines = Some(SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        });
        twin.config.xtick_label_loc = Some(plotato_core::TickLoc::Neither);
        twin.config.ytick_label_loc = Some(plotato_core::TickLoc::Neither);
        twin.config.xtick_loc = Some(plotato_core::TickLoc::Neither);
        twin.config.ytick_loc = Some(plotato_core::TickLoc::Neither);
        if is_twin_y {
            twin.twin_kind = Some(TwinKind::TwinY);
            twin.set_xlim(0.0, 1.0);
        } else {
            twin.twin_kind = Some(TwinKind::TwinX);
            twin.set_ylim(0.0, 1.0);
        }
        twin.add_series(SeriesSpec::Scatter {
            x: vec![data_pt.0],
            y: vec![data_pt.1],
            sizes: vec![64.0],
            color: red,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: plotato_style::MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 2,
            source_len: None,
            source_indices: None,
        });
        twin.add_annotation(AnnotationSpec {
            text: "X".into(),
            x: text_pt.0,
            y: text_pt.1,
            color: Some(blue),
            font_size: Some(16.0),
            align: TextAlign::Center,
            valign: TextVAlign::Center,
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
        });
        if is_twin_y {
            fig.axes_mut(0).unwrap().twin_y = Some(Box::new(twin));
        } else {
            fig.axes_mut(0).unwrap().twin_x = Some(Box::new(twin));
        }
        let layout = solve_layout(&fig).unwrap();
        assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));
        for (backend_name, img) in [
            (
                "CPU",
                crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap(),
            ),
            (
                "SVG",
                render_rgba_cpu_svg_fallback(&fig, &layout, dpi).unwrap(),
            ),
        ] {
            let rb = bbox_of(&img, is_red).expect("missing red scatter");
            let bb = bbox_of(&img, is_blue).expect("missing blue twin annotation");
            let r_cx = 0.5 * (rb.0 + rb.2) as f64;
            let r_cy = 0.5 * (rb.1 + rb.3) as f64;
            let b_cx = 0.5 * (bb.0 + bb.2) as f64;
            let b_cy = 0.5 * (bb.1 + bb.3) as f64;
            if is_twin_y {
                assert!(
                    (r_cy - b_cy).abs() < 6.0,
                    "Audit #4 ({case_name}, {backend_name}): twin_y annotation y={b_cy:.1} != scatter y={r_cy:.1}"
                );
            } else {
                assert!(
                    (r_cx - b_cx).abs() < 6.0,
                    "Audit #4 ({case_name}, {backend_name}): twin_x annotation x={b_cx:.1} != scatter x={r_cx:.1}"
                );
            }
        }
    }

    // --- Audit #5: Rotated rich mathtext stays strictly inside its bbox ---
    for rot_deg in [-90.0_f64, 90.0_f64] {
        let mut fig = make_bare_axes();
        fig.axes_mut(0).unwrap().add_annotation(AnnotationSpec {
            text: r"$\frac{x^2}{y}$".into(),
            x: 0.5,
            y: 0.5,
            color: Some(red),
            font_size: Some(25.0),
            align: TextAlign::Center,
            valign: TextVAlign::Top,
            font_weight: FontWeight::Normal,
            linespacing: None,
            in_axes_fraction: false,
            rotation_deg: rot_deg,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: Some(blue),
            bbox_pad: 2.0,
            bbox_radius_pt: Some(0.0),
            bbox_linewidth: Some(1.5),
            italic: false,
            clip_on: None,
        });
        let layout = solve_layout(&fig).unwrap();
        assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));
        for (backend_name, img) in [
            (
                "CPU",
                crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap(),
            ),
            (
                "SVG",
                render_rgba_cpu_svg_fallback(&fig, &layout, dpi).unwrap(),
            ),
        ] {
            let (rx0, ry0, rx1, ry1, rcnt) = bbox_of(&img, is_red).expect("missing red rich math");
            let (bx0, by0, bx1, by1, bcnt) = bbox_of(&img, is_blue).expect("missing blue bbox");
            assert!(rcnt > 40 && bcnt > 40);
            assert!(
                rx0 >= bx0 && rx1 <= bx1 && ry0 >= by0 && ry1 <= by1,
                "Audit #5 (rot={rot_deg}, {backend_name}): rich math ({rx0}..{rx1}, {ry0}..{ry1}) escaped bbox ({bx0}..{bx1}, {by0}..{by1})"
            );
        }
    }

    // --- Audit #6: Inner title box respects active font stack ("Arial, DejaVu Sans Mono") ---
    {
        let _lock = TEST_FONT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let mut fig = make_bare_axes();
        fig.theme.font_families = vec!["Arial".into(), "DejaVu Sans Mono".into()];
        fig.theme.axes_edgecolor = blue;
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.config.uctitle = Some("i".repeat(24));
            ax.config.title_bbox = true;
            ax.config.title_color = Some(red);
        }
        let layout = solve_layout(&fig).unwrap();
        assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));
        for (backend_name, img) in [
            (
                "CPU",
                crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap(),
            ),
            (
                "SVG",
                render_rgba_cpu_svg_fallback(&fig, &layout, dpi).unwrap(),
            ),
        ] {
            let (rx0, ry0, rx1, ry1, rcnt) = bbox_of(&img, is_red).expect("missing red mono title");
            let (bx0, by0, bx1, by1, bcnt) =
                bbox_of(&img, is_blue).expect("missing blue title bbox");
            assert!(rcnt > 80 && bcnt > 80);
            assert!(
                rx0 >= bx0 && rx1 <= bx1 && ry0 >= by0 && ry1 <= by1,
                "Audit #6 ({backend_name}): mono title ({rx0}..{rx1}, {ry0}..{ry1}) escaped title bbox ({bx0}..{bx1}, {by0}..{by1})"
            );
        }
    }
}

fn make_publication_benchmark_figure() -> FigureSpec {
    use plotato_core::{
        AbcConfig, AbcLocation, AnnotationSpec, AxesSpec, GridCell, PatchSpec, TwinKind,
    };
    use plotato_style::{FontWeight, HatchPattern, LineStyle, TextAlign, TextVAlign};

    let mut fig = FigureSpec::subplots(1, 1)
        .with_size_in(6.0, 4.0)
        .with_abc(AbcConfig {
            style: "a)".into(),
            loc: AbcLocation::UpperLeftInner,
        });
    let theme = fig.theme.clone();
    let xs: Vec<f64> = (0..200).map(|i| i as f64 * 0.05).collect();
    let y1: Vec<f64> = xs
        .iter()
        .map(|&x| (x * 1.2).sin() * (-0.08 * x).exp())
        .collect();
    let y2: Vec<f64> = xs
        .iter()
        .map(|&x| 0.6 * (x * 0.9).cos() * (-0.05 * x).exp())
        .collect();
    fig.add_line(0, xs.clone(), y1, Some(r"Model $\Phi_1(t)$"))
        .unwrap();
    fig.add_line(0, xs.clone(), y2, Some(r"Model $\Phi_2(t)$"))
        .unwrap();
    let sx: Vec<f64> = (0..25).map(|i| i as f64 * 0.4 + 0.2).collect();
    let sy: Vec<f64> = sx
        .iter()
        .map(|&x| (x * 1.2).sin() * (-0.08 * x).exp() + 0.05 * (x * 7.0).sin())
        .collect();
    fig.add_scatter(0, sx, sy, Some("Observations")).unwrap();
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.set_title(r"Damped Oscillator: $\alpha + \sqrt{x^2 + y^2} = \frac{E_0}{k_B T}$")
            .set_xlabel("Time ($t$)")
            .set_ylabel(r"Response ($\frac{d\Phi}{dt}$)");
        ax.add_patch(PatchSpec::HLine {
            y: 0.0,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::from_hex("#6b7280").unwrap(),
            linewidth: 1.0,
            linestyle: LineStyle::Dashed,
            alpha: 0.85,
            label: None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::VSpan {
            xmin: 2.0,
            xmax: 4.0,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::from_hex("#93c5fd").unwrap(),
            alpha: 0.22,
            edgecolor: None,
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Arrow {
            x: 1.3,
            y: 0.90,
            xytext: [4.2, 0.78],
            text: None,
            color: Color::from_hex("#b91c1c").unwrap(),
            linewidth: 1.1,
            head_length: 5.5,
            head_width: 4.0,
            font_size: Some(8.5),
            clip_text: Some("Peak response\n$\\omega_0 = 1.2$".into()),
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
            text: "Peak response\n$\\omega_0 = 1.2$".into(),
            x: 4.2,
            y: 0.78,
            color: Some(Color::from_hex("#7f1d1d").unwrap()),
            font_size: Some(8.5),
            align: TextAlign::Left,
            valign: TextVAlign::Center,
            font_weight: FontWeight::Normal,
            linespacing: Some(1.2),
            in_axes_fraction: false,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: Some(Color::rgba(1.0, 0.97, 0.88, 0.92)),
            bbox_edgecolor: Some(Color::from_hex("#b91c1c").unwrap()),
            bbox_pad: 3.0,
            bbox_radius_pt: Some(4.0),
            bbox_linewidth: Some(0.85),
            italic: false,
            clip_on: None,
        });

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
        tx.config.y_color = Some(Color::from_hex("#059669").unwrap());
        tx.set_ylabel(r"Cumulative Energy ($\int \Phi^2\,dt$)");
        let mut cum = 0.0;
        let energy: Vec<f64> = xs
            .iter()
            .map(|&x| {
                let v = (x * 1.2).sin() * (-0.08 * x).exp();
                cum += v * v * 0.05;
                cum
            })
            .collect();
        tx.add_line(xs, energy, Some("Energy"), &theme);
        ax.twin_x = Some(Box::new(tx));
    }
    fig.add_legend(GuideTarget::Axes(0), LegendLocation::LowerRight, None, None);
    fig
}

#[test]
#[ignore]
fn bench_wave2_cpu_direct_and_png_encode() {
    let dpi = 150.0;
    let runs = 7usize;

    let median = |mut v: Vec<f64>| -> f64 {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };

    // 1. Publication figure CPU PNG (150 DPI): SVG fallback vs cpu_direct
    let fig_pub = make_publication_benchmark_figure();
    let layout_pub = solve_layout(&fig_pub).unwrap();
    assert!(crate::cpu_direct::can_render_direct_cpu(
        &fig_pub,
        &layout_pub
    ));

    // Warmup
    let direct_img = crate::cpu_direct::render_rgba_cpu_direct(&fig_pub, &layout_pub, dpi).unwrap();
    let svg_img = render_rgba_cpu_svg_fallback(&fig_pub, &layout_pub, dpi).unwrap();
    let _ = encode_png(&direct_img).unwrap();
    let _ = encode_png(&svg_img).unwrap();
    let (pub_ssim, pub_mad) = compute_luminance_ssim(&direct_img, &svg_img);

    let mut t_pub_svg = Vec::with_capacity(runs);
    let mut t_pub_direct = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        let img = render_rgba_cpu_svg_fallback(&fig_pub, &layout_pub, dpi).unwrap();
        let _png = encode_png(&img).unwrap();
        t_pub_svg.push(t0.elapsed().as_secs_f64() * 1000.0);

        let t1 = Instant::now();
        let img = crate::cpu_direct::render_rgba_cpu_direct(&fig_pub, &layout_pub, dpi).unwrap();
        let _png = encode_png(&img).unwrap();
        t_pub_direct.push(t1.elapsed().as_secs_f64() * 1000.0);
    }
    eprintln!(
        "[BENCH pub_figure 150DPI] svg_fallback={:.2}ms | cpu_direct={:.2}ms | speedup={:.2}x | SSIM={pub_ssim:.4} MAD={pub_mad:.2}",
        median(t_pub_svg.clone()),
        median(t_pub_direct.clone()),
        median(t_pub_svg) / median(t_pub_direct)
    );

    // 2. 1k and 100k CPU PNG encode time (encode_png Fast + Balanced + full render_png_cpu)
    for (label, n) in [("1k", 1_000usize), ("100k", 100_000usize)] {
        let mut fig = FigureSpec::subplots(1, 1).with_size_in(6.0, 4.0);
        let xs: Vec<f64> = (0..n).map(|i| i as f64 / (n as f64)).collect();
        let ys: Vec<f64> = xs
            .iter()
            .map(|&x| (x * 20.0).sin() + 0.25 * (x * 97.0).cos())
            .collect();
        fig.add_line(0, xs, ys, Some("Signal")).unwrap();
        fig.axes_mut(0).unwrap().set_title(format!("{label} Line"));
        let layout = solve_layout(&fig).unwrap();
        let img = crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap();

        // Warmup
        let _ = encode_png(&img).unwrap();
        let _ = render_png_cpu_with_layout(&fig, &layout, dpi).unwrap();

        let mut t_enc_fast = Vec::with_capacity(runs);
        let mut t_enc_bal = Vec::with_capacity(runs);
        let mut t_full = Vec::with_capacity(runs);
        let mut len_fast = 0usize;
        let mut len_bal = 0usize;
        for _ in 0..runs {
            let t0 = Instant::now();
            let b = encode_png(&img).unwrap();
            t_enc_fast.push(t0.elapsed().as_secs_f64() * 1000.0);
            len_fast = b.len();

            let t1 = Instant::now();
            let mut out = Vec::with_capacity(img.pixels.len() / 4);
            {
                let mut enc = png::Encoder::new(&mut out, img.width, img.height);
                enc.set_color(png::ColorType::Rgba);
                enc.set_depth(png::BitDepth::Eight);
                enc.set_compression(png::Compression::Balanced);
                let mut w = enc.write_header().unwrap();
                w.write_image_data(&img.pixels).unwrap();
            }
            t_enc_bal.push(t1.elapsed().as_secs_f64() * 1000.0);
            len_bal = out.len();

            let t2 = Instant::now();
            let _ = render_png_cpu_with_layout(&fig, &layout, dpi).unwrap();
            t_full.push(t2.elapsed().as_secs_f64() * 1000.0);
        }
        eprintln!(
            "[BENCH {label} PNG 150DPI ({}x{})] encode_fast={:.2}ms ({len_fast}B) | encode_balanced={:.2}ms ({len_bal}B) | full_cpu_png={:.2}ms",
            img.width,
            img.height,
            median(t_enc_fast),
            median(t_enc_bal),
            median(t_full)
        );
    }
}
