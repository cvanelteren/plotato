use super::*;

#[test]
fn inset_axes_matplotlib_fraction_and_indicate_zoom() {
    let mut fig = FigureSpec::subplots(1, 1);
    let ax = &mut fig.axes[0];
    ax.config.xlim = Some((0.0, 10.0));
    ax.config.ylim = Some((0.0, 100.0));
    ax.series
        .push(line_series(vec![0.0, 10.0], vec![0.0, 100.0], None));

    let mut inset_ax = AxesSpec::new(50, ax.cell);
    inset_ax.config.xlim = Some((2.0, 4.0));
    inset_ax.config.ylim = Some((20.0, 40.0));
    inset_ax
        .series
        .push(line_series(vec![2.0, 4.0], vec![20.0, 40.0], None));

    // Matplotlib [x0, y0, width, height] from bottom-left: [0.55, 0.55, 0.40, 0.35]
    ax.insets.push(InsetSpec {
        bounds_frac: [0.55, 0.55, 0.40, 0.35],
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: true,
        indicator_color: Color::BLACK,
        indicator_linewidth: None,
        indicator_facecolor: None,
        indicator_dashed: false,
        axes: Box::new(inset_ax),
    });

    let layout = solve_layout(&fig).unwrap();
    let host = &layout.axes[0];
    assert_eq!(host.insets.len(), 1);
    let ins = &host.insets[0];

    // Exact Matplotlib bottom-left axes-fraction mapping
    let pb = host.plot_box;
    let expected_x = pb.x + 0.55 * pb.width;
    let expected_y = pb.y + (1.0 - 0.55 - 0.35) * pb.height;
    let expected_w = 0.40 * pb.width;
    let expected_h = 0.35 * pb.height;
    assert!((ins.axes.plot_box.x - expected_x).abs() < 1e-6);
    assert!((ins.axes.plot_box.y - expected_y).abs() < 1e-6);
    assert!((ins.axes.plot_box.width - expected_w).abs() < 1e-6);
    assert!((ins.axes.plot_box.height - expected_h).abs() < 1e-6);
    assert!(rect_contains(pb, ins.axes.plot_box));

    // Compact ticks
    assert!((2..=5).contains(&ins.axes.x_ticks.major.len()));
    assert!((2..=5).contains(&ins.axes.y_ticks.major.len()));

    // Indicator rect strictly inside host plot_box, matching [2, 4] x [20, 40]
    let ind = ins.indicator_rect.expect("indicator_rect missing");
    assert!(rect_contains(pb, ind));
    assert!((ind.x - (pb.x + 0.2 * pb.width)).abs() < 1e-6);
    assert!((ind.width - 0.2 * pb.width).abs() < 1e-6);
    assert!((ind.y - (pb.y + 0.6 * pb.height)).abs() < 1e-6);
    assert!((ind.height - 0.2 * pb.height).abs() < 1e-6);

    // 2 clean non-crossing connectors
    assert_eq!(ins.connectors.len(), 2);
    // Verify connectors do not cross: check segment intersection
    let (a0, a1) = ins.connectors[0];
    let (b0, b1) = ins.connectors[1];
    let cross = |o: [f64; 2], p: [f64; 2], q: [f64; 2]| {
        (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    };
    let d1 = cross(a0, a1, b0);
    let d2 = cross(a0, a1, b1);
    let d3 = cross(b0, b1, a0);
    let d4 = cross(b0, b1, a1);
    let strictly_crossing = (d1 * d2 < 0.0) && (d3 * d4 < 0.0);
    assert!(!strictly_crossing, "zoom connectors must not cross");
}

#[test]
fn secondary_axes_top_and_right_zero_overlap_with_title() {
    let mut fig = FigureSpec::subplots(1, 1);
    let ax = &mut fig.axes[0];
    ax.config.title = Some("Spectral Response".to_string());
    ax.config.xlabel = Some("Frequency (THz)".to_string());
    ax.config.ylabel = Some("Temperature (C)".to_string());
    ax.series
        .push(line_series(vec![0.0, 100.0], vec![0.0, 50.0], None));

    ax.config.secondary_axes.push(SecondaryAxisSpec {
        side: Side::Top,
        tick_values: vec![0.0, 50.0, 100.0],
        tick_labels: vec!["Inf".into(), "6 um".into(), "3 um".into()],
        label: Some("Wavelength".to_string()),
    });
    ax.config.secondary_axes.push(SecondaryAxisSpec {
        side: Side::Right,
        tick_values: vec![0.0, 25.0, 50.0],
        tick_labels: vec!["273".into(), "298".into(), "323".into()],
        label: Some("Kelvin (K)".to_string()),
    });

    let layout = solve_layout(&fig).unwrap();
    let ax_l = &layout.axes[0];
    assert_eq!(ax_l.secondary_axes.len(), 2);

    let top_sec = &ax_l.secondary_axes[0];
    assert_eq!(top_sec.side, Side::Top);
    assert_eq!(top_sec.ticks.len(), 3);
    let top_lbl = top_sec.label.as_ref().expect("top secondary label missing");
    let title = ax_l.title.as_ref().expect("title missing");
    assert!(top_lbl.y < ax_l.plot_box.y);
    assert!(
        title.y + 0.5 * title.font_size < top_lbl.y - 0.5 * top_lbl.font_size,
        "title (y={}) overlaps top secondary axis label (y={})",
        title.y,
        top_lbl.y
    );

    let right_sec = &ax_l.secondary_axes[1];
    assert_eq!(right_sec.side, Side::Right);
    assert_eq!(right_sec.ticks.len(), 3);
    let right_lbl = right_sec
        .label
        .as_ref()
        .expect("right secondary label missing");
    assert!(right_lbl.x > ax_l.plot_box.right());
    assert!(right_lbl.x < layout.figure_width_pt);
}

#[test]
fn abc_location_outer_left_placed_left_of_y_tick_labels() {
    let mut fig = FigureSpec::subplots(1, 2);
    fig.grid.share_y = ShareMode::None;
    fig.abc = Some(AbcConfig {
        style: "a".to_string(),
        loc: AbcLocation::OuterLeft,
    });
    for ax in &mut fig.axes {
        ax.config.title = Some("Panel".to_string());
        ax.series
            .push(line_series(vec![0.0, 10.0], vec![0.0, 1000.0], None));
    }

    let layout = solve_layout(&fig).unwrap();
    for ax_l in &layout.axes {
        let abc = ax_l.abc_label.as_ref().expect("OuterLeft abc missing");
        let title = ax_l.title.as_ref().expect("title missing");
        assert_eq!(abc.align, TextAlign::Right);
        // Must sit strictly to the left of plot_box.x by at least tick mark + tick label width + 4pt
        let max_ytick_w = ax_l
            .y_ticks
            .major
            .iter()
            .map(|t| {
                plotato_style::measure_text_size_for_family(
                    &t.label,
                    fig.theme.tick_label_size,
                    false,
                    fig.theme.primary_font_family(),
                )
                .0
            })
            .fold(0.0_f64, f64::max);
        assert!(
            abc.x <= ax_l.plot_box.x - max_ytick_w - 4.0 + 1e-6,
            "abc.x ({}) should be left of y-tick labels (plot_box.x={}, max_ytick_w={})",
            abc.x,
            ax_l.plot_box.x,
            max_ytick_w
        );
        // Aligned vertically with title
        assert!((abc.y - title.y).abs() < 1e-6);
        // Does not clip off the left edge of the figure
        let (abc_w, _) = plotato_style::measure_text_size_for_family(
            &abc.text,
            abc.font_size,
            true,
            fig.theme.primary_font_family(),
        );
        assert!(abc.x - abc_w >= -1e-6);
    }
}

#[test]
fn align_row_titles_aligns_siblings_across_top_panel() {
    let mut fig = FigureSpec::subplots(1, 2);
    fig.grid.align_row_titles = true;
    fig.abc = Some(AbcConfig {
        style: "(a)".to_string(),
        loc: AbcLocation::UpperLeftOuter,
    });
    fig.axes[0].config.title = Some("With Top Panel".to_string());
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 10.0], vec![0.0, 10.0], None));
    let mut top_ax = AxesSpec::new(99, fig.axes[0].cell);
    top_ax
        .series
        .push(line_series(vec![0.0, 10.0], vec![0.0, 5.0], None));
    fig.axes[0].panels.push(PanelSpec {
        side: Side::Top,
        width_pt: 36.0,
        pad_pt: 4.4,
        axes: Box::new(top_ax),
        share: true,
    });

    fig.axes[1].config.title = Some("Plain Sibling".to_string());
    fig.axes[1]
        .series
        .push(line_series(vec![0.0, 10.0], vec![0.0, 10.0], None));

    let layout = solve_layout(&fig).unwrap();
    let t0 = layout.axes[0].title.as_ref().unwrap();
    let t1 = layout.axes[1].title.as_ref().unwrap();
    let a0 = layout.axes[0].abc_label.as_ref().unwrap();
    let a1 = layout.axes[1].abc_label.as_ref().unwrap();
    let top_panel = &layout.axes[0].panels[0];

    // Exact same y for sibling titles and UpperLeftOuter abc labels
    assert!((t0.y - t1.y).abs() < 1e-6);
    assert!((a0.y - a1.y).abs() < 1e-6);
    assert!((t0.y - a0.y).abs() < 1e-6);
    // Both sit cleanly above the top panel
    assert!(t0.y < top_panel.axes.plot_box.y);
    assert!(t1.y < top_panel.axes.plot_box.y);
}

#[test]
fn stacked_colorbars_and_marginal_panel_on_same_side() {
    let mut fig = FigureSpec::subplots(1, 1);
    let ax = &mut fig.axes[0];
    ax.series
        .push(line_series(vec![0.0, 10.0], vec![0.0, 20.0], None));

    let mut right_panel_ax = AxesSpec::new(20, ax.cell);
    right_panel_ax
        .series
        .push(line_series(vec![0.0, 5.0], vec![0.0, 20.0], None));
    ax.panels.push(PanelSpec {
        side: Side::Right,
        width_pt: 36.0,
        pad_pt: 4.4,
        axes: Box::new(right_panel_ax),
        share: true,
    });

    fig.add_colorbar(
        GuideTarget::Axes(0),
        Side::Right,
        "Fire",
        0.0,
        1.0,
        Some("CB1"),
    );
    fig.add_colorbar(
        GuideTarget::Axes(0),
        Side::Right,
        "Ice",
        -10.0,
        10.0,
        Some("CB2"),
    );

    let layout = solve_layout(&fig).unwrap();
    let canvas = Rect::new(0.0, 0.0, layout.figure_width_pt, layout.figure_height_pt);
    let host = &layout.axes[0];
    let panel_rect = host.panels[0].axes.plot_box;
    let cb1 = layout.colorbars[0].bar_rect;
    let cb2 = layout.colorbars[1].bar_rect;

    // Strictly non-overlapping rects ordered left-to-right: host < panel < cb1 < cb2
    assert!(!rects_overlap(host.plot_box, panel_rect));
    assert!(!rects_overlap(panel_rect, cb1));
    assert!(!rects_overlap(cb1, cb2));
    assert!(!rects_overlap(host.plot_box, cb1));
    assert!(!rects_overlap(host.plot_box, cb2));
    assert!(host.plot_box.right() < panel_rect.x);
    assert!(panel_rect.right() < cb1.x);
    assert!(cb1.right() < cb2.x);

    // Exact vertical edge alignment across host, right panel, cb1, and cb2
    assert!((panel_rect.y - host.plot_box.y).abs() < 1e-6);
    assert!((panel_rect.bottom() - host.plot_box.bottom()).abs() < 1e-6);
    assert!((cb1.y - host.plot_box.y).abs() < 1e-6);
    assert!((cb1.bottom() - host.plot_box.bottom()).abs() < 1e-6);
    assert!((cb2.y - host.plot_box.y).abs() < 1e-6);
    assert!((cb2.bottom() - host.plot_box.bottom()).abs() < 1e-6);

    // All strictly inside figure canvas
    assert!(rect_contains(canvas, panel_rect));
    assert!(rect_contains(canvas, cb1));
    assert!(rect_contains(canvas, cb2));
}

#[test]
fn barbs_tricolor_tricontour_bounds() {
    let mut fig = FigureSpec::subplots(1, 3);
    fig.grid.share_x = ShareMode::None;
    fig.grid.share_y = ShareMode::None;

    fig.axes[0].series.push(SeriesSpec::Barbs {
        x: vec![0.0, 10.0],
        y: vec![0.0, 20.0],
        u: vec![5.0, -5.0],
        v: vec![10.0, 10.0],
        color: Color::BLACK,
        length_pt: 7.0,
        linewidth: 0.8,
        alpha: 1.0,
        label: None,
        zorder: 1,
        increments: None,
        flip_barb: None,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
    });
    fig.axes[1].series.push(SeriesSpec::TriColor {
        x: vec![0.0, 10.0, 5.0],
        y: vec![0.0, 0.0, 8.0],
        z: vec![1.0, 2.0, 3.0],
        triangles: Some(vec![[0, 1, 2]]),
        colormap: "Viridis".to_string(),
        vmin: None,
        vmax: None,
        edgecolor: None,
        edgewidth: 0.5,
        alpha: 1.0,
        label: None,
        zorder: 1,
    });
    fig.axes[2].series.push(SeriesSpec::TriContour {
        x: vec![-4.0, 4.0, 0.0],
        y: vec![-2.0, -2.0, 6.0],
        z: vec![0.0, 1.0, 2.0],
        triangles: None,
        levels: vec![0.5, 1.5],
        filled: true,
        colormap: "Fire".to_string(),
        vmin: None,
        vmax: None,
        linewidth: 1.0,
        alpha: 1.0,
        label: None,
        zorder: 1,
    });

    let layout = solve_layout(&fig).unwrap();

    // Barbs: 5% margins on [0, 10] and [0, 20]
    assert!((layout.axes[0].x_bounds.0 - (-0.5)).abs() < 1e-9);
    assert!((layout.axes[0].x_bounds.1 - 10.5).abs() < 1e-9);
    assert!((layout.axes[0].y_bounds.0 - (-1.0)).abs() < 1e-9);
    assert!((layout.axes[0].y_bounds.1 - 21.0).abs() < 1e-9);

    // TriColor: tight 0% margins
    assert_eq!(layout.axes[1].x_bounds, (0.0, 10.0));
    assert_eq!(layout.axes[1].y_bounds, (0.0, 8.0));

    // TriContour: tight 0% margins
    assert_eq!(layout.axes[2].x_bounds, (-4.0, 4.0));
    assert_eq!(layout.axes[2].y_bounds, (-2.0, 6.0));
}

#[test]
fn tier1_grid_spacing_super_labels_share_levels_and_abc_locations() {
    let mut fig = FigureSpec::subplots(2, 2);
    fig.grid.wspace_pt = Some(24.0);
    fig.grid.hspace_pt = Some(18.0);
    fig.grid.left_pad_pt = Some(12.0);
    fig.grid.right_pad_pt = Some(14.0);
    fig.grid.top_pad_pt = Some(10.0);
    fig.grid.bottom_pad_pt = Some(16.0);
    fig.grid.left_labels = vec!["Row 0".into(), "Row 1".into()];
    fig.grid.right_labels = vec!["R0".into(), "R1".into()];
    fig.grid.top_labels = vec!["Col 0".into(), "Col 1".into()];
    fig.grid.bottom_labels = vec!["B0".into(), "B1".into()];
    fig.grid.share_x_level = Some(2); // share limits, keep interior ticklabels
    fig.grid.share_y_level = Some(4); // share limits + ticklabels + panels

    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 5.0], vec![0.0, 10.0], None));
    fig.axes[1]
        .series
        .push(line_series(vec![0.0, 5.0], vec![0.0, 20.0], None));
    fig.axes[2]
        .series
        .push(line_series(vec![0.0, 15.0], vec![0.0, 5.0], None));
    fig.axes[3]
        .series
        .push(line_series(vec![0.0, 5.0], vec![0.0, 5.0], None));

    let mut panel_ax = AxesSpec::new(50, fig.axes[0].cell);
    panel_ax
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 2.0], None));
    fig.axes[0].panels.push(PanelSpec {
        side: Side::Right,
        width_pt: 24.0,
        pad_pt: 4.0,
        axes: Box::new(panel_ax),
        share: true,
    });

    fig.abc = Some(AbcConfig {
        style: "(a)".into(),
        loc: AbcLocation::CenterOuter,
    });
    fig.axes[1].config.abc_override = Some("Custom".into());
    fig.axes[1].config.abc_loc_override = Some(AbcLocation::LowerRightInner);
    fig.axes[2].config.abc_loc_override = Some(AbcLocation::OuterRight);
    fig.axes[3].config.abc_loc_override = Some(AbcLocation::UpperRightOuter);

    let layout = solve_layout(&fig).unwrap();

    // share_x_level = 2 shares limits on col 0 (axes 0 & 2) but keeps interior x ticklabels
    assert_eq!(layout.axes[0].x_bounds, layout.axes[2].x_bounds);
    assert!(layout.axes[0].show_x_ticklabels);
    assert!(layout.axes[2].show_x_ticklabels);

    // share_y_level = 4 shares y limits on row 0 (axes 0 & 1), hides interior y ticklabels,
    // AND shares host y_bounds into Right panel on axes 0!
    assert_eq!(layout.axes[0].y_bounds, layout.axes[1].y_bounds);
    assert!(layout.axes[0].show_y_ticklabels);
    assert!(!layout.axes[1].show_y_ticklabels);
    assert_eq!(
        layout.axes[0].panels[0].axes.y_bounds,
        layout.axes[0].y_bounds
    );

    // 8 grid super-labels emitted in span_labels
    assert_eq!(layout.span_labels.len(), 8);

    // ABC overrides & locations
    assert_eq!(layout.axes[0].abc_label.as_ref().unwrap().text, "(a)");
    assert_eq!(
        layout.axes[0].abc_label.as_ref().unwrap().align,
        TextAlign::Center
    );
    assert_eq!(layout.axes[1].abc_label.as_ref().unwrap().text, "Custom");
    assert!(layout.axes[1].abc_label.as_ref().unwrap().y > layout.axes[1].plot_box.center_y());
    assert!(layout.axes[2].abc_label.as_ref().unwrap().x > layout.axes[2].plot_box.right());
    assert_eq!(
        layout.axes[3].abc_label.as_ref().unwrap().align,
        TextAlign::Right
    );
}

#[test]
fn tier1_colorbar_length_frac_discrete_and_legend_order_center() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));

    // Outer colorbar with length_frac = 0.5 and Discrete norm
    fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Axes(0),
        side: Side::Right,
        colormap: "Fire".into(),
        vmin: 0.0,
        vmax: 100.0,
        label: Some("Discrete".into()),
        ticks: None,
        width_pt: None,
        pad_pt: None,
        extend: ColorbarExtend::Both,
        inset: None,
        norm: Some(plotato_core::ColorNorm::Discrete {
            boundaries: vec![0.0, 25.0, 50.0, 75.0, 100.0],
            inner: Box::new(plotato_core::ColorNorm::Linear),
            inner_vmin: None,
            inner_vmax: None,
            descending: false,
        }),
        length_frac: Some(0.5),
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

    // Legend with alphabetize, reverse, order="C", center=true, 3 items in 2 cols -> ragged row 2
    fig.guides.push(GuideSpec::Legend {
        target: GuideTarget::Axes(0),
        loc: LegendLocation::OuterBottom,
        entries: vec![
            LegendEntry {
                label: "Beta".into(),
                color: Color::BLACK,
                kind: LegendSwatchKind::Patch,
                markersize: Some(6.0),
                edgecolor: Some(Color::WHITE),
                hatch: Some(HatchPattern::Slash),
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            },
            LegendEntry {
                label: "Alpha".into(),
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
                label: "Gamma".into(),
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
        ],
        title: None,
        ncols: Some(2),
        frameon: Some(true),
        fontsize: None,
        order: Some("C".into()),
        center: true,
        alphabetize: true,
        reverse: true,
        facecolor: Some(Color::from_hex("#f0f0f0").unwrap()),
        edgecolor: Some(Color::from_hex("#333333").unwrap()),
        frame_alpha: Some(0.5),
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

    let layout = solve_layout(&fig).unwrap();
    let pb = layout.axes[0].plot_box;
    let cb = &layout.colorbars[0];
    assert!((cb.bar_rect.height - 0.5 * pb.height).abs() < 1e-6);
    assert!((cb.bar_rect.center_y() - pb.center_y()).abs() < 1e-6);
    assert!(cb.draw_edges);
    assert!(cb.reverse);
    assert_eq!(cb.tick_loc, Some(Side::Left));
    assert!(cb.ticks.major.len() >= 3);

    let leg = &layout.legends[0];
    // Alphabetized (Alpha, Beta, Gamma) then reversed -> Gamma, Beta, Alpha
    assert_eq!(leg.items[0].entry.label, "Gamma");
    assert_eq!(leg.items[1].entry.label, "Beta");
    assert_eq!(leg.items[2].entry.label, "Alpha");
    // Beta's markersize/edgecolor/hatch propagated onto LegendItemLayout
    assert_eq!(leg.items[1].markersize, Some(6.0));
    assert_eq!(leg.items[1].edgecolor, Some(Color::WHITE));
    assert_eq!(leg.items[1].hatch, Some(HatchPattern::Slash));
    // Centered ragged second row ("Alpha") is shifted right of column 0
    assert!(leg.items[2].swatch_rect.x > leg.items[0].swatch_rect.x);
    assert_eq!(leg.facecolor, Color::from_hex("#f0f0f0").unwrap());
    assert_eq!(leg.edgecolor, Color::from_hex("#333333").unwrap());
    assert!((leg.framealpha - 0.5).abs() < 1e-6);
}
