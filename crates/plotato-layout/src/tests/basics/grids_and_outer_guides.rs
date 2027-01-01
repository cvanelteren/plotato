use super::*;

#[test]
fn single_1x1_with_labels_colorbar_and_inner_legend() {
    let mut fig = FigureSpec::subplots(1, 1);
    let ax = &mut fig.axes[0];
    ax.config.title = Some("Signal Response".to_string());
    ax.config.xlabel = Some("Time (s)".to_string());
    ax.config.ylabel = Some("Amplitude (V)".to_string());
    ax.series.push(line_series(
        vec![0.0, 10.0],
        vec![0.0, 20.0],
        Some("Channel A"),
    ));

    fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Axes(0),
        side: Side::Right,
        colormap: "Fire".to_string(),
        vmin: 0.0,
        vmax: 1.0,
        label: Some("Intensity".to_string()),
        ticks: None,
        width_pt: None,
        pad_pt: None,
        extend: ColorbarExtend::Neither,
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
    fig.guides.push(GuideSpec::Legend {
        target: GuideTarget::Axes(0),
        loc: LegendLocation::UpperRight,
        entries: vec![LegendEntry {
            label: "Channel A".to_string(),
            color: Color::BLACK,
            kind: LegendSwatchKind::Line {
                linewidth: 1.45,
                linestyle: LineStyle::Solid,
                marker: MarkerShape::None,
            },
            markersize: None,
            edgecolor: None,
            hatch: None,
            markerfacecolor: None,
            markeredgewidth: None,
            text_color: None,
            entry_id: None,
            source: None,
        }],
        title: None,
        ncols: None,
        frameon: None,
        fontsize: None,
        order: None,
        center: false,
        alphabetize: false,
        reverse: false,
        facecolor: None,
        edgecolor: None,
        frame_alpha: None,
        align: plotato_core::GuideAlign::Center,
        fancybox: None,
        shadow: false,
        columnspacing_pt: None,
        pad_pt: None,
        borderpad_pt: None,
        handlelength_pt: None,
        handletextpad_pt: None,
        labelspacing_pt: None,
        bbox_to_anchor: None,
        bbox_to_anchor_size: None,
        label_color: None,
        title_color: None,
        id: None,
    });

    let layout = solve_layout(&fig).expect("1x1 layout should succeed");
    assert_eq!(layout.axes.len(), 1);
    let ax_l = &layout.axes[0];

    // Auto refwidth = 2.7 in = 194.4 pt, aspect = 4/3 -> height = 145.8 pt
    assert!((ax_l.plot_box.width - 194.4).abs() < 1e-6);
    assert!((ax_l.plot_box.height - 194.4).abs() < 1e-6);

    // 5% UltraPlot data margins on [0, 10] and [0, 20]
    assert!((ax_l.x_bounds.0 - (-0.5)).abs() < 1e-9);
    assert!((ax_l.x_bounds.1 - 10.5).abs() < 1e-9);
    assert!((ax_l.y_bounds.0 - (-1.0)).abs() < 1e-9);
    assert!((ax_l.y_bounds.1 - 21.0).abs() < 1e-9);

    // Positioned texts
    let title = ax_l.title.as_ref().unwrap();
    let xlabel = ax_l.xlabel.as_ref().unwrap();
    let ylabel = ax_l.ylabel.as_ref().unwrap();
    assert!(title.y < ax_l.plot_box.y);
    assert!(xlabel.y > ax_l.plot_box.bottom());
    assert!(ylabel.x < ax_l.plot_box.x);
    assert!((ylabel.rotation_deg - (-90.0)).abs() < 1e-6);

    // Colorbar right of plot_box, 14.4 pt wide
    assert_eq!(layout.colorbars.len(), 1);
    let cb = &layout.colorbars[0];
    assert!((cb.bar_rect.width - 14.4).abs() < 1e-6);
    assert!((cb.bar_rect.height - ax_l.plot_box.height).abs() < 1e-6);
    assert!(cb.bar_rect.x > ax_l.plot_box.right());
    assert!(!rects_overlap(ax_l.plot_box, cb.bar_rect));
    assert!(cb.bar_rect.right() < layout.figure_width_pt);

    // Inner legend strictly inside plot_box, swatch width = em-scaled handlelength (1.6 * fs)
    assert_eq!(layout.legends.len(), 1);
    let leg = &layout.legends[0];
    assert!(rect_contains(ax_l.plot_box, leg.box_rect));
    assert_eq!(leg.items.len(), 1);
    let expected_sw = plotato_style::em_to_pt(layout.theme.legend_handlelength_em, leg.fontsize);
    assert!((leg.items[0].swatch_rect.width - expected_sw).abs() < 1e-6);
}

#[test]
fn grid_2x2_shared_axes_span_labels_and_abc() {
    let mut fig = FigureSpec::subplots(2, 2);
    fig.suptitle = Some("2x2 Shared Experiment".to_string());
    fig.abc = Some(AbcConfig {
        style: "(a)".to_string(),
        loc: AbcLocation::UpperLeftOuter,
    });

    // Different data ranges per subplot to verify synchronization
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 4.0], vec![0.0, 10.0], None));
    fig.axes[1]
        .series
        .push(line_series(vec![0.0, 10.0], vec![5.0, 20.0], None));
    fig.axes[2]
        .series
        .push(line_series(vec![2.0, 8.0], vec![-4.0, 4.0], None));
    fig.axes[3]
        .series
        .push(line_series(vec![1.0, 5.0], vec![0.0, 8.0], None));

    for ax in &mut fig.axes {
        ax.config.xlabel = Some("Time (s)".to_string());
        ax.config.ylabel = Some("Value".to_string());
    }

    let layout = solve_layout(&fig).expect("2x2 layout should succeed");
    assert!(layout.suptitle.is_some());
    assert_eq!(layout.axes.len(), 4);

    // Interior tick label hiding (Auto mode)
    assert!(!layout.axes[0].show_x_ticklabels);
    assert!(layout.axes[0].show_y_ticklabels);
    assert!(!layout.axes[1].show_x_ticklabels);
    assert!(!layout.axes[1].show_y_ticklabels);
    assert!(layout.axes[2].show_x_ticklabels);
    assert!(layout.axes[2].show_y_ticklabels);
    assert!(layout.axes[3].show_x_ticklabels);
    assert!(!layout.axes[3].show_y_ticklabels);

    // Shared X bounds per column: col 0 = (0, 2), col 1 = (1, 3)
    assert_eq!(layout.axes[0].x_bounds, layout.axes[2].x_bounds);
    assert_eq!(layout.axes[1].x_bounds, layout.axes[3].x_bounds);
    // Col 0 raw [0, 8] -> 5% margin [-0.4, 8.4]
    assert!((layout.axes[0].x_bounds.0 - (-0.4)).abs() < 1e-9);
    assert!((layout.axes[0].x_bounds.1 - 8.4).abs() < 1e-9);

    // Shared Y bounds per row: row 0 = (0, 1), row 1 = (2, 3)
    assert_eq!(layout.axes[0].y_bounds, layout.axes[1].y_bounds);
    assert_eq!(layout.axes[2].y_bounds, layout.axes[3].y_bounds);
    // Row 0 raw [0, 20] -> 5% margin [-1.0, 21.0]
    assert!((layout.axes[0].y_bounds.0 - (-1.0)).abs() < 1e-9);
    assert!((layout.axes[0].y_bounds.1 - 21.0).abs() < 1e-9);

    // Spanning labels promoted, individual labels cleared on bottom row / left col
    assert_eq!(layout.span_labels.len(), 2);
    assert_eq!(layout.span_labels[0].text, "Time (s)");
    assert_eq!(layout.span_labels[1].text, "Value");
    assert!(layout.axes[2].xlabel.is_none());
    assert!(layout.axes[3].xlabel.is_none());
    assert!(layout.axes[0].ylabel.is_none());
    assert!(layout.axes[2].ylabel.is_none());

    // ABC labels
    let abcs: Vec<&str> = layout
        .axes
        .iter()
        .map(|a| a.abc_label.as_ref().unwrap().text.as_str())
        .collect();
    assert_eq!(abcs, vec!["(a)", "(b)", "(c)", "(d)"]);

    // Zero overlapping plot_boxes
    for i in 0..4 {
        for j in (i + 1)..4 {
            assert!(
                !rects_overlap(layout.axes[i].plot_box, layout.axes[j].plot_box),
                "plot_box {i} and {j} overlap"
            );
            assert!(
                !rects_overlap(layout.axes[i].outer_box, layout.axes[j].outer_box),
                "outer_box {i} and {j} overlap"
            );
        }
    }
}

#[test]
fn abc_formatting_styles() {
    assert_eq!(solver::format_abc_label("a", 0), "a");
    assert_eq!(solver::format_abc_label("a", 2), "c");
    assert_eq!(solver::format_abc_label("A", 0), "A");
    assert_eq!(solver::format_abc_label("A", 1), "B");
    assert_eq!(solver::format_abc_label("(a)", 0), "(a)");
    assert_eq!(solver::format_abc_label("(a)", 3), "(d)");
    assert_eq!(solver::format_abc_label("a.", 0), "a.");
    assert_eq!(solver::format_abc_label("a.", 1), "b.");
}

#[test]
fn rowspan_colspan_gridspec_no_overlap() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.grid.nrows = 2;
    fig.grid.ncols = 2;
    fig.grid.width_ratios = vec![1.0, 1.0];
    fig.grid.height_ratios = vec![1.0, 1.0];
    fig.axes = vec![
        AxesSpec::new(
            0,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 2,
            },
        ),
        AxesSpec::new(
            1,
            GridCell {
                row: 1,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        ),
        AxesSpec::new(
            2,
            GridCell {
                row: 1,
                col: 1,
                rowspan: 1,
                colspan: 1,
            },
        ),
    ];
    fig.axes[0].config.title = Some("Full Width Top".to_string());
    fig.axes[1].config.title = Some("Bottom Left".to_string());
    fig.axes[2].config.title = Some("Bottom Right".to_string());

    let layout = solve_layout(&fig).expect("colspan layout should succeed");
    assert_eq!(layout.axes.len(), 3);
    let top = layout.axes[0].plot_box;
    let bl = layout.axes[1].plot_box;
    let br = layout.axes[2].plot_box;

    assert!((top.x - bl.x).abs() < 1e-6);
    assert!((top.right() - br.right()).abs() < 1e-6);
    assert!(top.width > bl.width + br.width);
    assert!(!rects_overlap(top, bl));
    assert!(!rects_overlap(top, br));
    assert!(!rects_overlap(bl, br));
}

#[test]
fn outer_bottom_legend_and_right_spanning_colorbar() {
    let mut fig = FigureSpec::subplots(2, 2);
    for (idx, ax) in fig.axes.iter_mut().enumerate() {
        ax.config.title = Some(format!("Panel {idx}"));
        ax.config.xlabel = Some("X Axis".to_string());
        ax.config.ylabel = Some("Y Axis".to_string());
        ax.series.push(SeriesSpec::Image {
            data: vec![0.0, 1.0, 2.0, 3.0],
            nrows: 2,
            ncols: 2,
            extent: Some([0.0, 10.0, 0.0, 10.0]),
            colormap: "Fire".to_string(),
            vmin: Some(0.0),
            vmax: Some(3.0),
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
    }

    // Right spanning colorbar across rows 0..=1 on col 1
    fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::GridSpan {
            row_start: 0,
            row_end: 1,
            col_start: 1,
            col_end: 1,
        },
        side: Side::Right,
        colormap: "Fire".to_string(),
        vmin: 0.0,
        vmax: 3.0,
        label: Some("Temperature (K)".to_string()),
        ticks: Some(vec![0.0, 1.0, 2.0, 3.0]),
        width_pt: None,
        pad_pt: None,
        extend: ColorbarExtend::Neither,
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

    // Figure-level outer bottom multi-column legend
    fig.guides.push(GuideSpec::Legend {
        target: GuideTarget::Figure,
        loc: LegendLocation::OuterBottom,
        entries: vec![
            LegendEntry {
                label: "Model A".to_string(),
                color: Color::BLACK,
                kind: LegendSwatchKind::Patch,
                markersize: None,
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            },
            LegendEntry {
                label: "Model B".to_string(),
                color: Color::rgb(0.8, 0.2, 0.2),
                kind: LegendSwatchKind::Patch,
                markersize: None,
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            },
            LegendEntry {
                label: "Obs".to_string(),
                color: Color::rgb(0.2, 0.4, 0.8),
                kind: LegendSwatchKind::Marker {
                    marker: MarkerShape::Circle,
                },
                markersize: None,
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            },
        ],
        title: Some("Datasets".to_string()),
        ncols: Some(3),
        frameon: Some(true),
        fontsize: None,
        order: None,
        center: false,
        alphabetize: false,
        reverse: false,
        facecolor: None,
        edgecolor: None,
        frame_alpha: None,
        align: plotato_core::GuideAlign::Center,
        fancybox: None,
        shadow: false,
        columnspacing_pt: None,
        pad_pt: None,
        borderpad_pt: None,
        handlelength_pt: None,
        handletextpad_pt: None,
        labelspacing_pt: None,
        bbox_to_anchor: None,
        bbox_to_anchor_size: None,
        label_color: None,
        title_color: None,
        id: None,
    });

    let layout = solve_layout(&fig).expect("spanning guides layout should succeed");
    let fig_rect = Rect::new(0.0, 0.0, layout.figure_width_pt, layout.figure_height_pt);

    assert_eq!(layout.colorbars.len(), 1);
    let cb = &layout.colorbars[0];
    assert!(!cb.horizontal);
    assert!(cb.bar_rect.x > layout.axes[1].plot_box.right());
    assert!((cb.bar_rect.y - layout.axes[1].plot_box.y).abs() < 1e-6);
    assert!((cb.bar_rect.bottom() - layout.axes[3].plot_box.bottom()).abs() < 1e-6);
    assert!(rect_contains(fig_rect, cb.bar_rect));

    assert_eq!(layout.legends.len(), 1);
    let leg = &layout.legends[0];
    assert!(rect_contains(fig_rect, leg.box_rect));
    assert!(leg.frameon);
    assert_eq!(leg.items.len(), 3);
    // 3 columns in 1 row -> all 3 items share the same y
    assert!((leg.items[0].label_y - leg.items[1].label_y).abs() < 1e-6);
    assert!((leg.items[1].label_y - leg.items[2].label_y).abs() < 1e-6);
    assert!(leg.items[0].swatch_rect.x < leg.items[1].swatch_rect.x);
    assert!(leg.items[1].swatch_rect.x < leg.items[2].swatch_rect.x);

    // Outer bottom legend must lie below the promoted span x label and all axes
    let span_x = layout
        .span_labels
        .iter()
        .find(|s| s.text == "X Axis")
        .unwrap();
    assert!(leg.box_rect.y > span_x.y);

    // Zero overlap between colorbar, legend, and all axes plot/outer boxes
    assert!(!rects_overlap(cb.bar_rect, leg.box_rect));
    for ax in &layout.axes {
        assert!(!rects_overlap(ax.plot_box, cb.bar_rect));
        assert!(!rects_overlap(ax.plot_box, leg.box_rect));
        assert!(!rects_overlap(ax.outer_box, cb.bar_rect));
        assert!(!rects_overlap(ax.outer_box, leg.box_rect));
        // Image tight 0% margin
        assert_eq!(ax.x_bounds, (0.0, 10.0));
        assert_eq!(ax.y_bounds, (0.0, 10.0));
    }
}

#[test]
fn explicit_size_in_vs_auto_refwidth() {
    let mut fig_auto = FigureSpec::subplots(1, 2);
    fig_auto.grid.width_ratios = vec![2.0, 1.0];
    fig_auto.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
    fig_auto.axes[1]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
    let l_auto = solve_layout(&fig_auto).unwrap();
    let ref_w = inches_to_pt(fig_auto.grid.ref_width_in);
    assert!((l_auto.axes[0].plot_box.width - 2.0 * ref_w).abs() < 1e-6);
    assert!((l_auto.axes[1].plot_box.width - 1.0 * ref_w).abs() < 1e-6);

    let mut fig_fixed = fig_auto;
    fig_fixed.size_in = Some((8.0, 4.0));
    let l_fixed = solve_layout(&fig_fixed).unwrap();
    assert!((l_fixed.figure_width_pt - 576.0).abs() < 1e-6);
    assert!((l_fixed.figure_height_pt - 288.0).abs() < 1e-6);
    assert!((l_fixed.axes[0].plot_box.width / l_fixed.axes[1].plot_box.width - 2.0).abs() < 1e-6);
    assert!(!rects_overlap(
        l_fixed.axes[0].outer_box,
        l_fixed.axes[1].outer_box
    ));
}
