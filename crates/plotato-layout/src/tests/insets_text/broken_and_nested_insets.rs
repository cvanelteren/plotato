use super::*;

#[test]
fn hidden_host_broken_x_edge_insets_stay_inside_page_at_large_and_compact_sizes() {
    for (w_in, h_in) in [(7.6, 3.6), (4.0, 2.0)] {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.size_in = Some((w_in, h_in));
        let cell = fig.axes[0].cell;
        make_hidden_host_spec(&mut fig.axes[0], Some("Embedded Broken X-Axis"));

        let mut left_ax = AxesSpec::new(10, cell);
        left_ax.config.xlim = Some((0.0, 10.0));
        left_ax.config.ylim = Some((0.0, 100.0));
        left_ax.config.xlabel = Some("Time (s)".to_string());
        left_ax.config.xlabel_pos = Some(0.5 / 0.475);
        left_ax.config.ylabel = Some("Amplitude (mV)".to_string());
        left_ax.series.push(line_series(
            vec![0.0, 5.0, 10.0],
            vec![5.0, 45.0, 80.0],
            None,
        ));

        let mut right_ax = AxesSpec::new(11, cell);
        right_ax.config.xlim = Some((90.0, 100.0));
        right_ax.config.ylim = Some((0.0, 100.0));
        right_ax.config.yticks = Some(Vec::new());
        right_ax.series.push(line_series(
            vec![90.0, 95.0, 100.0],
            vec![82.0, 91.0, 98.0],
            None,
        ));

        fig.axes[0]
            .insets
            .push(make_inset(10, cell, [0.0, 0.0, 0.475, 1.0], left_ax));
        fig.axes[0]
            .insets
            .push(make_inset(11, cell, [0.525, 0.0, 0.475, 1.0], right_ax));

        let layout = solve_layout(&fig).unwrap();
        let host = &layout.axes[0];
        assert!(
            host.plot_box.x > 25.0,
            "expected non-zero left gutter for inset ticks/ylabel at {w_in}x{h_in}, got plot_box.x={}",
            host.plot_box.x
        );
        assert!(
            layout.figure_height_pt - host.plot_box.bottom() > 20.0,
            "expected non-zero bottom gutter for inset ticks/xlabel at {w_in}x{h_in}, got bottom gap={}",
            layout.figure_height_pt - host.plot_box.bottom()
        );
        assert_all_axes_and_insets_strictly_inside_page(&layout);
    }
}

#[test]
fn hidden_host_broken_2x2_and_y_stacked_edge_insets_stay_inside_page() {
    // 1. 2x2 broken (both X and Y)
    let mut fig_2x2 = FigureSpec::subplots(1, 1);
    fig_2x2.size_in = Some((6.0, 4.0));
    let cell = fig_2x2.axes[0].cell;
    make_hidden_host_spec(&mut fig_2x2.axes[0], Some("2x2 Broken Axis"));

    let mut tl = AxesSpec::new(20, cell);
    tl.config.xlim = Some((0.0, 10.0));
    tl.config.ylim = Some((900.0, 1000.0));
    tl.config.xticks = Some(Vec::new());
    tl.config.ylabel = Some("Signal (a.u.)".to_string());
    tl.config.ylabel_pos = Some(0.5 - 0.525 / 0.475 * 0.5);
    tl.series
        .push(line_series(vec![0.0, 10.0], vec![910.0, 990.0], None));

    let mut tr = AxesSpec::new(21, cell);
    tr.config.xlim = Some((90.0, 100.0));
    tr.config.ylim = Some((900.0, 1000.0));
    tr.config.xticks = Some(Vec::new());
    tr.config.yticks = Some(Vec::new());
    tr.series
        .push(line_series(vec![90.0, 100.0], vec![920.0, 995.0], None));

    let mut bl = AxesSpec::new(22, cell);
    bl.config.xlim = Some((0.0, 10.0));
    bl.config.ylim = Some((0.0, 10.0));
    bl.config.xlabel = Some("Index (k)".to_string());
    bl.config.xlabel_pos = Some(0.5 / 0.475);
    bl.series
        .push(line_series(vec![0.0, 10.0], vec![1.0, 8.0], None));

    let mut br = AxesSpec::new(23, cell);
    br.config.xlim = Some((90.0, 100.0));
    br.config.ylim = Some((0.0, 10.0));
    br.config.yticks = Some(Vec::new());
    br.series
        .push(line_series(vec![90.0, 100.0], vec![2.0, 9.0], None));

    fig_2x2.axes[0]
        .insets
        .push(make_inset(20, cell, [0.0, 0.525, 0.475, 0.475], tl));
    fig_2x2.axes[0]
        .insets
        .push(make_inset(21, cell, [0.525, 0.525, 0.475, 0.475], tr));
    fig_2x2.axes[0]
        .insets
        .push(make_inset(22, cell, [0.0, 0.0, 0.475, 0.475], bl));
    fig_2x2.axes[0]
        .insets
        .push(make_inset(23, cell, [0.525, 0.0, 0.475, 0.475], br));

    let layout_2x2 = solve_layout(&fig_2x2).unwrap();
    assert_all_axes_and_insets_strictly_inside_page(&layout_2x2);

    // 2. Y-only stacked broken insets (including top inset title + compact size)
    let mut fig_y = FigureSpec::subplots(1, 1);
    fig_y.size_in = Some((4.2, 3.0));
    let cell_y = fig_y.axes[0].cell;
    make_hidden_host_spec(&mut fig_y.axes[0], Some("Stacked Broken Y-Axis"));

    let mut top_ax = AxesSpec::new(30, cell_y);
    top_ax.config.xlim = Some((0.0, 50.0));
    top_ax.config.ylim = Some((500.0, 1000.0));
    top_ax.config.xticks = Some(Vec::new());
    top_ax.config.title = Some("Upper Regime".to_string());
    top_ax.config.ylabel = Some("Counts".to_string());
    top_ax
        .series
        .push(line_series(vec![0.0, 50.0], vec![550.0, 950.0], None));

    let mut bot_ax = AxesSpec::new(31, cell_y);
    bot_ax.config.xlim = Some((0.0, 50.0));
    bot_ax.config.ylim = Some((0.0, 20.0));
    bot_ax.config.xlabel = Some("Frequency (Hz)".to_string());
    bot_ax
        .series
        .push(line_series(vec![0.0, 50.0], vec![1.0, 18.0], None));

    fig_y.axes[0]
        .insets
        .push(make_inset(30, cell_y, [0.0, 0.53, 1.0, 0.47], top_ax));
    fig_y.axes[0]
        .insets
        .push(make_inset(31, cell_y, [0.0, 0.0, 1.0, 0.47], bot_ax));

    let layout_y = solve_layout(&fig_y).unwrap();
    assert_all_axes_and_insets_strictly_inside_page(&layout_y);
    // Host title must sit cleanly above the top inset's own title
    let host_title = layout_y.axes[0].title.as_ref().expect("host title");
    let top_inset_title = layout_y.axes[0].insets[0]
        .axes
        .title
        .as_ref()
        .expect("top inset title");
    assert!(
        text_bbox(host_title).bottom() <= text_bbox(top_inset_title).y + 1e-6,
        "host title {:?} collided with top inset title {:?}",
        text_bbox(host_title),
        text_bbox(top_inset_title)
    );
}

#[test]
fn broken_inset_host_in_1x2_grid_does_not_overlap_sibling_axes() {
    let mut fig = FigureSpec::subplots(1, 2);
    fig.size_in = Some((8.0, 3.2));
    fig.grid.share_x = ShareMode::None;
    fig.grid.share_y = ShareMode::None;

    // Axes 0: hidden host with broken-x edge insets
    let cell0 = fig.axes[0].cell;
    make_hidden_host_spec(&mut fig.axes[0], Some("Broken Left Panel"));

    let mut left_ax = AxesSpec::new(100, cell0);
    left_ax.config.xlim = Some((0.0, 10.0));
    left_ax.config.ylim = Some((0.0, 50.0));
    left_ax.config.xlabel = Some("Delay (ms)".to_string());
    left_ax.config.xlabel_pos = Some(0.5 / 0.475);
    left_ax.config.ylabel = Some("Voltage (mV)".to_string());
    left_ax
        .series
        .push(line_series(vec![0.0, 10.0], vec![2.0, 48.0], None));

    let mut right_ax = AxesSpec::new(101, cell0);
    right_ax.config.xlim = Some((900.0, 1000.0));
    right_ax.config.ylim = Some((0.0, 50.0));
    right_ax.config.yticks = Some(Vec::new());
    right_ax
        .series
        .push(line_series(vec![900.0, 1000.0], vec![45.0, 10.0], None));

    fig.axes[0]
        .insets
        .push(make_inset(100, cell0, [0.0, 0.0, 0.475, 1.0], left_ax));
    fig.axes[0]
        .insets
        .push(make_inset(101, cell0, [0.525, 0.0, 0.475, 1.0], right_ax));

    // Axes 1: standard Cartesian sibling plot with its own ticks & ylabel
    fig.axes[1].config.title = Some("Sibling Panel".to_string());
    fig.axes[1].config.xlabel = Some("Epoch".to_string());
    fig.axes[1].config.ylabel = Some("Loss (nats)".to_string());
    fig.axes[1].config.xlim = Some((0.0, 20.0));
    fig.axes[1].config.ylim = Some((0.0, 5.0));
    fig.axes[1]
        .series
        .push(line_series(vec![0.0, 20.0], vec![4.5, 0.2], None));

    let layout = solve_layout(&fig).unwrap();
    assert_all_axes_and_insets_strictly_inside_page(&layout);
    assert!(
        !rects_overlap(layout.axes[0].outer_box, layout.axes[1].outer_box),
        "axes 0 outer_box {:?} overlapped axes 1 outer_box {:?}",
        layout.axes[0].outer_box,
        layout.axes[1].outer_box
    );

    let mut boxes0 = Vec::new();
    collect_axes_and_inset_chrome_bboxes(&layout.axes[0], &layout.theme, &mut boxes0);
    let union0 = boxes0
        .iter()
        .map(|(_, r)| *r)
        .reduce(union_rect)
        .expect("axes 0 chrome");
    let mut boxes1 = Vec::new();
    collect_axes_and_inset_chrome_bboxes(&layout.axes[1], &layout.theme, &mut boxes1);
    let union1 = boxes1
        .iter()
        .map(|(_, r)| *r)
        .reduce(union_rect)
        .expect("axes 1 chrome");

    assert!(
        !rects_overlap(union0, layout.axes[1].outer_box),
        "axes 0 inset chrome bbox {union0:?} overlapped axes 1 outer_box {:?}",
        layout.axes[1].outer_box
    );
    assert!(
        !rects_overlap(union0, union1),
        "axes 0 inset chrome bbox {union0:?} overlapped axes 1 chrome bbox {union1:?}"
    );
}

#[test]
fn interior_zoom_inset_does_not_change_host_plot_box() {
    let mut fig_base = FigureSpec::subplots(1, 1);
    fig_base.size_in = Some((6.0, 4.0));
    fig_base.axes[0].config.xlim = Some((0.0, 10.0));
    fig_base.axes[0].config.ylim = Some((0.0, 100.0));
    fig_base.axes[0].config.xlabel = Some("X".to_string());
    fig_base.axes[0].config.ylabel = Some("Y".to_string());
    fig_base.axes[0].config.title = Some("Zoom Inset Invariance".to_string());
    fig_base.axes[0]
        .series
        .push(line_series(vec![0.0, 10.0], vec![0.0, 100.0], None));

    let mut fig_with_zoom = fig_base.clone();
    let cell = fig_with_zoom.axes[0].cell;
    let mut zoom_ax = AxesSpec::new(77, cell);
    zoom_ax.config.xlim = Some((2.0, 4.0));
    zoom_ax.config.ylim = Some((20.0, 40.0));
    zoom_ax
        .series
        .push(line_series(vec![2.0, 4.0], vec![20.0, 40.0], None));
    fig_with_zoom.axes[0].insets.push(InsetSpec {
        bounds_frac: [0.55, 0.55, 0.35, 0.35],
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: true,
        indicator_color: Color::BLACK,
        indicator_linewidth: None,
        indicator_facecolor: None,
        indicator_dashed: false,
        axes: Box::new(zoom_ax),
    });

    let layout_base = solve_layout(&fig_base).unwrap();
    let layout_zoom = solve_layout(&fig_with_zoom).unwrap();
    let pb0 = layout_base.axes[0].plot_box;
    let pb1 = layout_zoom.axes[0].plot_box;
    assert!(
        (pb0.x - pb1.x).abs() < 1e-9
            && (pb0.y - pb1.y).abs() < 1e-9
            && (pb0.width - pb1.width).abs() < 1e-9
            && (pb0.height - pb1.height).abs() < 1e-9,
        "interior zoom inset unexpectedly altered host plot_box: base={pb0:?} vs zoom={pb1:?}"
    );
}

#[test]
fn nested_edge_touching_insets_reserve_overhang_recursively() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((5.0, 3.0));
    let cell = fig.axes[0].cell;
    make_hidden_host_spec(&mut fig.axes[0], Some("Nested Edge Inset"));

    let mut outer_inset_ax = AxesSpec::new(200, cell);
    make_hidden_host_spec(&mut outer_inset_ax, None);

    let mut inner_inset_ax = AxesSpec::new(201, cell);
    inner_inset_ax.config.xlim = Some((0.0, 100.0));
    inner_inset_ax.config.ylim = Some((0.0, 1000.0));
    inner_inset_ax.config.xlabel = Some("Nested X".to_string());
    inner_inset_ax.config.ylabel = Some("Nested Y".to_string());
    inner_inset_ax
        .series
        .push(line_series(vec![0.0, 100.0], vec![0.0, 1000.0], None));

    outer_inset_ax
        .insets
        .push(make_inset(201, cell, [0.0, 0.0, 1.0, 1.0], inner_inset_ax));
    fig.axes[0]
        .insets
        .push(make_inset(200, cell, [0.0, 0.0, 0.5, 1.0], outer_inset_ax));

    let layout = solve_layout(&fig).unwrap();
    assert_all_axes_and_insets_strictly_inside_page(&layout);
}

#[test]
fn empty_custom_tick_labels_hide_all_major_labels() {
    let mut fig = FigureSpec::subplots(1, 2);
    fig.add_line(
        0,
        vec![0.0, 1.0, 2.0, 3.0],
        vec![0.0, 10.0, 20.0, 30.0],
        None,
    )
    .unwrap();
    fig.axes[0].config.xticklabels = Some(vec![]);
    fig.axes[0].config.yticklabels = Some(vec![]);

    // Also test with explicit custom xticks/yticks
    fig.add_line(1, vec![0.0, 1.0, 2.0], vec![0.0, 5.0, 10.0], None)
        .unwrap();
    fig.axes[1].config.xticks = Some(vec![0.0, 1.0, 2.0]);
    fig.axes[1].config.xticklabels = Some(vec![]);
    fig.axes[1].config.yticks = Some(vec![0.0, 5.0, 10.0]);
    fig.axes[1].config.yticklabels = Some(vec![]);

    let layout = solve_layout(&fig).unwrap();
    for ax in &layout.axes {
        assert!(!ax.x_ticks.major.is_empty());
        assert!(!ax.y_ticks.major.is_empty());
        assert!(ax.x_ticks.major.iter().all(|t| t.label.is_empty()));
        assert!(ax.y_ticks.major.iter().all(|t| t.label.is_empty()));
    }
}
