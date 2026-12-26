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

#[test]
fn theme_override_and_axes_config_typography_and_grid_overrides() {
    use plotato_core::{AbcConfig, AbcLocation, ThemeOverride};
    use plotato_style::{FontWeight, LineStyle};

    let mut fig = FigureSpec::subplots(1, 2).with_suptitle("Main Suptitle");
    fig.grid.span_x = false;
    fig.grid.span_y = false;
    fig.abc = Some(AbcConfig {
        style: "(a)".into(),
        loc: AbcLocation::UpperLeftOuter,
    });
    fig.theme_override = Some(ThemeOverride {
        grid_linestyle: Some(LineStyle::Dashed),
        title_weight: Some(FontWeight::Bold),
        title_color: Some(Color::from_hex("#112233").unwrap()),
        label_pad: Some(9.0),
        suptitle_size: Some(15.0),
        suptitle_weight: Some(FontWeight::Normal),
        suptitle_pad: Some(11.0),
        abc_size: Some(13.0),
        abc_weight: Some(FontWeight::Medium),
        abc_color: Some(Color::from_hex("#445566").unwrap()),
        ..ThemeOverride::default()
    });
    for ax in &mut fig.axes {
        ax.config.title = Some("Panel".into());
        ax.config.xlabel = Some("X".into());
        ax.config.ylabel = Some("Y".into());
        ax.series
            .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
    }
    // Per-axes overrides on axes 1
    fig.axes[1].config.title_weight = Some(FontWeight::Normal);
    fig.axes[1].config.title_color = Some(Color::from_hex("#aa0000").unwrap());
    fig.axes[1].config.abc_size = Some(16.0);
    fig.axes[1].config.abc_color = Some(Color::from_hex("#00aa00").unwrap());
    fig.axes[1].config.label_pad_x = Some(14.0);
    fig.axes[1].config.label_pad_y = Some(16.0);
    fig.axes[1].config.grid_linestyle = Some(LineStyle::Dotted);
    fig.axes[1].config.grid_linewidth = Some(1.2);
    fig.axes[1].config.grid_alpha = Some(0.4);
    fig.axes[1].config.spine_linewidth = Some(1.5);

    let layout = solve_layout(&fig).unwrap();
    let sup = layout.suptitle.as_ref().unwrap();
    assert!((sup.font_size - 15.0).abs() < 1e-9);
    assert_eq!(sup.weight, FontWeight::Normal);

    // Axes 0 inherits ThemeOverride
    let a0 = &layout.axes[0];
    assert_eq!(layout.theme.grid_linestyle, LineStyle::Dashed);
    assert_eq!(a0.title.as_ref().unwrap().weight, FontWeight::Bold);
    assert_eq!(a0.title.as_ref().unwrap().color.to_hex(), "#112233");
    assert!((a0.abc_label.as_ref().unwrap().font_size - 13.0).abs() < 1e-9);
    assert_eq!(a0.abc_label.as_ref().unwrap().weight, FontWeight::Medium);
    assert_eq!(a0.abc_label.as_ref().unwrap().color.to_hex(), "#445566");

    // Axes 1 uses per-axes overrides
    let a1 = &layout.axes[1];
    assert_eq!(a1.title.as_ref().unwrap().weight, FontWeight::Normal);
    assert_eq!(a1.title.as_ref().unwrap().color.to_hex(), "#aa0000");
    assert!((a1.abc_label.as_ref().unwrap().font_size - 16.0).abs() < 1e-9);
    assert_eq!(a1.abc_label.as_ref().unwrap().color.to_hex(), "#00aa00");
    assert_eq!(a1.grid_linestyle, Some(LineStyle::Dotted));
    assert_eq!(a1.grid_linewidth, Some(1.2));
    assert_eq!(a1.grid_alpha, Some(0.4));
    assert_eq!(a1.spine_linewidth, Some(1.5));
    assert!(a1.xlabel.as_ref().unwrap().y > a0.xlabel.as_ref().unwrap().y + 4.0);
}

#[test]
fn legend_columnspacing_pad_and_bbox_to_anchor() {
    use plotato_core::GuideAlign;

    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("Alpha"))
        .unwrap();
    fig.add_line(0, vec![0.0, 1.0], vec![1.0, 0.0], Some("Beta"))
        .unwrap();
    let entries = fig.auto_legend_entries(&GuideTarget::Axes(0));

    // 1. Larger columnspacing widens 2-column legend box
    fig.guides.push(GuideSpec::Legend {
        target: GuideTarget::Axes(0),
        loc: LegendLocation::UpperLeft,
        entries: entries.clone(),
        title: None,
        ncols: Some(2),
        frameon: Some(true),
        fontsize: None,
        order: None,
        center: false,
        alphabetize: false,
        reverse: false,
        facecolor: None,
        edgecolor: None,
        frame_alpha: None,
        align: GuideAlign::Center,
        fancybox: None,
        shadow: false,
        columnspacing_pt: Some(4.0),
        pad_pt: Some(3.0),
        bbox_to_anchor: None,
        bbox_to_anchor_size: None,
        label_color: None,
        title_color: None,
        id: None,
    });
    fig.guides.push(GuideSpec::Legend {
        target: GuideTarget::Axes(0),
        loc: LegendLocation::UpperLeft,
        entries: entries.clone(),
        title: None,
        ncols: Some(2),
        frameon: Some(true),
        fontsize: None,
        order: None,
        center: false,
        alphabetize: false,
        reverse: false,
        facecolor: None,
        edgecolor: None,
        frame_alpha: None,
        align: GuideAlign::Center,
        fancybox: None,
        shadow: false,
        columnspacing_pt: Some(24.0),
        pad_pt: Some(10.0),
        bbox_to_anchor: Some([0.5, 0.25]),
        bbox_to_anchor_size: None,
        label_color: None,
        title_color: None,
        id: None,
    });

    let layout = solve_layout(&fig).unwrap();
    let l_tight = &layout.legends[0];
    let l_wide = &layout.legends[1];
    let pb = layout.axes[0].plot_box;

    // Width increases by (24 - 4) + 2*(10 - 3) = 34pt
    assert!(
        ((l_wide.box_rect.width - l_tight.box_rect.width) - 34.0).abs() < 1e-6,
        "expected +34pt width delta, got {}",
        l_wide.box_rect.width - l_tight.box_rect.width
    );
    // UpperLeft with bbox_to_anchor=[0.5, 0.25] places top-left at (pb.x + 0.5*w, pb.bottom - 0.25*h)
    assert!((l_wide.box_rect.x - (pb.x + 0.5 * pb.width)).abs() < 1e-6);
    assert!((l_wide.box_rect.y - (pb.bottom() - 0.25 * pb.height)).abs() < 1e-6);
    assert_eq!(l_wide.columnspacing_pt, Some(24.0));
    assert_eq!(l_wide.pad_pt, Some(10.0));
    assert_eq!(l_wide.bbox_to_anchor, Some([0.5, 0.25]));
}

#[test]
fn explicit_wspace_hspace_set_exact_inter_panel_gap() {
    let mut fig = FigureSpec::subplots(2, 2);
    fig.grid.share_x = ShareMode::None;
    fig.grid.share_y = ShareMode::None;
    for ax in &mut fig.axes {
        ax.config.xlabel = Some("Time".into());
        ax.config.ylabel = Some("Signal".into());
        ax.series
            .push(line_series(vec![0.0, 100.0], vec![0.0, 100.0], None));
    }
    fig.grid.wspace_pt = Some(14.0);
    fig.grid.hspace_pt = Some(20.0);

    let layout = solve_layout(&fig).unwrap();
    let gap_x = layout.axes[1].plot_box.x - layout.axes[0].plot_box.right();
    let gap_y = layout.axes[2].plot_box.y - layout.axes[0].plot_box.bottom();
    assert!(
        (gap_x - 14.0).abs() < 1e-6,
        "expected exact wspace gap 14pt, got {gap_x}"
    );
    assert!(
        (gap_y - 20.0).abs() < 1e-6,
        "expected exact hspace gap 20pt, got {gap_y}"
    );
}

#[test]
fn dejavu_sans_theme_override_widens_legend_layout_over_default() {
    let label = "Wide Legend iiiii Label";
    let mut fig_def = FigureSpec::subplots(1, 1);
    fig_def
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some(label))
        .unwrap();
    fig_def.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);

    // Monospace is installed on Linux, macOS, and Windows and always measures wider
    // than proportional sans-serif on narrow-glyph strings like "iiiii".
    let mut fig_mono = fig_def.clone();
    fig_mono.theme_override = Some(plotato_core::ThemeOverride {
        font_family: Some("monospace".into()),
        ..plotato_core::ThemeOverride::default()
    });

    let lay_def = solve_layout(&fig_def).unwrap();
    let lay_mono = solve_layout(&fig_mono).unwrap();
    assert!(
        lay_mono.legends[0].box_rect.width > lay_def.legends[0].box_rect.width + 4.0,
        "monospace legend should reserve wider box ({} vs {})",
        lay_mono.legends[0].box_rect.width,
        lay_def.legends[0].box_rect.width
    );

    // When host sans-serif is narrower than DejaVu Sans (e.g., TeX Gyre Heros / Helvetica
    // alongside DejaVu Sans), the DejaVu Sans override must also widen the legend box.
    let w_def = plotato_style::measure_text_size_for_family(label, 9.0, false, "sans-serif").0;
    let w_dj = plotato_style::measure_text_size_for_family(label, 9.0, false, "DejaVu Sans").0;
    if w_dj > w_def + 1.0 {
        let mut fig_dj = fig_def.clone();
        fig_dj.theme_override = Some(plotato_core::ThemeOverride {
            font_family: Some("DejaVu Sans".into()),
            ..plotato_core::ThemeOverride::default()
        });
        let lay_dj = solve_layout(&fig_dj).unwrap();
        assert!(
            lay_dj.legends[0].box_rect.width > lay_def.legends[0].box_rect.width + 1.0,
            "DejaVu Sans legend should reserve wider box ({} vs {})",
            lay_dj.legends[0].box_rect.width,
            lay_def.legends[0].box_rect.width
        );
    }
}

#[test]
fn anchored_legend_reserves_overhang_and_honors_4_tuple_size() {
    use plotato_core::GuideAlign;

    // 1. Overhanging anchor (1.02, 1.0) with UpperLeft must fit strictly inside figure canvas
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("Series A"))
        .unwrap();
    fig.add_line(0, vec![0.0, 1.0], vec![1.0, 0.0], Some("Series B"))
        .unwrap();
    let entries = fig.auto_legend_entries(&GuideTarget::Axes(0));
    fig.guides.push(GuideSpec::Legend {
        target: GuideTarget::Axes(0),
        loc: LegendLocation::UpperLeft,
        entries: entries.clone(),
        title: None,
        ncols: Some(1),
        frameon: Some(true),
        fontsize: None,
        order: None,
        center: false,
        alphabetize: false,
        reverse: false,
        facecolor: None,
        edgecolor: None,
        frame_alpha: None,
        align: GuideAlign::Center,
        fancybox: None,
        shadow: false,
        columnspacing_pt: None,
        pad_pt: None,
        bbox_to_anchor: Some([1.02, 1.0]),
        bbox_to_anchor_size: None,
        label_color: None,
        title_color: None,
        id: None,
    });
    let layout = solve_layout(&fig).unwrap();
    let leg = &layout.legends[0];
    let pb = layout.axes[0].plot_box;
    assert!(
        leg.box_rect.x >= pb.right(),
        "anchored legend at x=1.02 should sit to the right of plot_box"
    );
    assert!(
        leg.box_rect.right() <= layout.figure_width_pt + 1e-6,
        "anchored legend right ({}) must fit inside figure width ({})",
        leg.box_rect.right(),
        layout.figure_width_pt
    );

    // 2. 4-tuple (0.1, 0.2, 0.6, 0.5) with LowerRight aligns bottom-right to (x+w, y)
    let mut fig4 = FigureSpec::subplots(1, 1);
    fig4.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("S1"))
        .unwrap();
    fig4.guides.push(GuideSpec::Legend {
        target: GuideTarget::Axes(0),
        loc: LegendLocation::LowerRight,
        entries,
        title: None,
        ncols: Some(1),
        frameon: Some(true),
        fontsize: None,
        order: None,
        center: false,
        alphabetize: false,
        reverse: false,
        facecolor: None,
        edgecolor: None,
        frame_alpha: None,
        align: GuideAlign::Center,
        fancybox: None,
        shadow: false,
        columnspacing_pt: None,
        pad_pt: None,
        bbox_to_anchor: Some([0.1, 0.2]),
        bbox_to_anchor_size: Some([0.6, 0.5]),
        label_color: None,
        title_color: None,
        id: None,
    });
    let lay4 = solve_layout(&fig4).unwrap();
    let pb4 = lay4.axes[0].plot_box;
    let leg4 = &lay4.legends[0];
    assert!((leg4.box_rect.right() - (pb4.x + 0.7 * pb4.width)).abs() < 1e-6);
    assert!((leg4.box_rect.bottom() - (pb4.bottom() - 0.2 * pb4.height)).abs() < 1e-6);
    assert_eq!(leg4.bbox_to_anchor_size, Some([0.6, 0.5]));
}

#[test]
fn unshared_2x2_span_suppresses_all_duplicate_axis_labels() {
    let mut fig = FigureSpec::subplots(2, 2);
    fig.grid.share_x = ShareMode::None;
    fig.grid.share_y = ShareMode::None;
    fig.grid.span_x = true;
    fig.grid.span_y = true;
    for ax in &mut fig.axes {
        ax.config.xlabel = Some("X".into());
        ax.config.ylabel = Some("Y".into());
        ax.series
            .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
    }
    let layout = solve_layout(&fig).unwrap();
    for ax in &layout.axes {
        assert!(
            ax.xlabel.is_none(),
            "axes {} should not duplicate spanned xlabel",
            ax.axes_id
        );
        assert!(
            ax.ylabel.is_none(),
            "axes {} should not duplicate spanned ylabel",
            ax.axes_id
        );
    }
    let x_spans: Vec<_> = layout
        .span_labels
        .iter()
        .filter(|s| s.text == "X")
        .collect();
    let y_spans: Vec<_> = layout
        .span_labels
        .iter()
        .filter(|s| s.text == "Y")
        .collect();
    assert_eq!(x_spans.len(), 1);
    assert_eq!(y_spans.len(), 1);
}

#[test]
fn asymmetric_errorbar_bounds_honor_xerr_low_and_yerr_low() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].series.push(SeriesSpec::ErrorBar {
        x: vec![10.0],
        y: vec![10.0],
        xerr: Some(vec![1.0]),
        yerr: Some(vec![1.0]),
        xerr_low: Some(vec![6.0]),
        yerr_low: Some(vec![7.0]),
        color: Color::BLACK,
        ecolor: None,
        linewidth: 1.0,
        elinewidth: None,
        capsize: 3.0,
        capthick: None,
        marker: MarkerShape::Circle,
        markersize: 4.0,
        alpha: 1.0,
        label: None,
        zorder: 0,
    });
    let layout = solve_layout(&fig).unwrap();
    assert!(layout.axes[0].x_bounds.0 <= 4.0);
    assert!(layout.axes[0].x_bounds.1 >= 11.0);
    assert!(layout.axes[0].y_bounds.0 <= 3.0);
    assert!(layout.axes[0].y_bounds.1 >= 11.0);
}

#[test]
fn asymmetric_errorbar_nan_arm_does_not_mirror_other_side() {
    // Upper-only: yerr=[0.4], yerr_low=[NaN] must NOT expand lower y_bounds below ~5.0
    let mut fig_up = FigureSpec::subplots(1, 1);
    fig_up.axes[0].series.push(SeriesSpec::ErrorBar {
        x: vec![5.0],
        y: vec![5.0],
        xerr: Some(vec![0.4]),
        yerr: Some(vec![0.4]),
        xerr_low: Some(vec![f64::NAN]),
        yerr_low: Some(vec![f64::NAN]),
        color: Color::BLACK,
        ecolor: None,
        linewidth: 0.0,
        elinewidth: None,
        capsize: 3.0,
        capthick: None,
        marker: MarkerShape::None,
        markersize: 0.0,
        alpha: 1.0,
        label: None,
        zorder: 0,
    });
    let lay_up = solve_layout(&fig_up).unwrap();
    assert!(
        lay_up.axes[0].x_bounds.0 >= 4.95,
        "xerr_low=NaN must not mirror xerr downward: {:?}",
        lay_up.axes[0].x_bounds
    );
    assert!(lay_up.axes[0].x_bounds.1 >= 5.4);
    assert!(
        lay_up.axes[0].y_bounds.0 >= 4.95,
        "yerr_low=NaN must not mirror yerr downward: {:?}",
        lay_up.axes[0].y_bounds
    );
    assert!(lay_up.axes[0].y_bounds.1 >= 5.4);

    // Lower-only: yerr=[NaN], yerr_low=[0.2] must NOT expand upper y_bounds above ~5.0
    let mut fig_dn = FigureSpec::subplots(1, 1);
    fig_dn.axes[0].series.push(SeriesSpec::ErrorBar {
        x: vec![5.0],
        y: vec![5.0],
        xerr: None,
        yerr: Some(vec![f64::NAN]),
        xerr_low: None,
        yerr_low: Some(vec![0.2]),
        color: Color::BLACK,
        ecolor: None,
        linewidth: 0.0,
        elinewidth: None,
        capsize: 3.0,
        capthick: None,
        marker: MarkerShape::None,
        markersize: 0.0,
        alpha: 1.0,
        label: None,
        zorder: 0,
    });
    let lay_dn = solve_layout(&fig_dn).unwrap();
    assert!(lay_dn.axes[0].y_bounds.0 <= 4.8);
    assert!(
        lay_dn.axes[0].y_bounds.1 <= 5.05,
        "yerr=NaN must not mirror yerr_low upward: {:?}",
        lay_dn.axes[0].y_bounds
    );
}

#[test]
fn real_glyph_metrics_and_rich_mathtext_size_layout_accurately() {
    // Wide vs narrow legend labels reflect real glyph widths
    let mut fig_wide = FigureSpec::subplots(1, 1);
    fig_wide
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("WWWWWWWWWW"))
        .unwrap();
    fig_wide.add_legend(
        plotato_core::GuideTarget::Axes(0),
        plotato_core::LegendLocation::UpperRight,
        None,
        None,
    );
    let mut fig_narrow = FigureSpec::subplots(1, 1);
    fig_narrow
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("iiiiiiiiii"))
        .unwrap();
    fig_narrow.add_legend(
        plotato_core::GuideTarget::Axes(0),
        plotato_core::LegendLocation::UpperRight,
        None,
        None,
    );

    let lw = solve_layout(&fig_wide).unwrap();
    let ln = solve_layout(&fig_narrow).unwrap();
    assert!(
        lw.legends[0].box_rect.width > ln.legends[0].box_rect.width * 1.8,
        "WWWWWWWWWW legend ({}) should be much wider than iiiiiiiiii legend ({})",
        lw.legends[0].box_rect.width,
        ln.legends[0].box_rect.width
    );

    // Tall matrix title reserves taller top margin than plain title
    let mut fig_plain = FigureSpec::subplots(1, 1);
    fig_plain
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    fig_plain.axes[0].config.title = Some("Plain Title".into());

    let mut fig_mat = FigureSpec::subplots(1, 1);
    fig_mat
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    fig_mat.axes[0].config.title =
        Some(r"$\mathbb{E}[\sqrt{x^2+y^2}] = \begin{pmatrix} a & b \\ c & d \end{pmatrix}$".into());

    let lp = solve_layout(&fig_plain).unwrap();
    let lm = solve_layout(&fig_mat).unwrap();
    assert!(
        lm.axes[0].plot_box.y > lp.axes[0].plot_box.y + 4.0,
        "matrix title should reserve extra top margin (mat y={} vs plain y={})",
        lm.axes[0].plot_box.y,
        lp.axes[0].plot_box.y
    );
}

#[test]
fn text_mode_typst_and_plain_metrics_control_layout() {
    let styled = "#text(fill: red)[$x$]";
    let (w_typst, _) = measure_text_for_mode(styled, 9.0, false, "TeX Gyre Heros", TextMode::Typst);
    let (w_x, _) = measure_text_for_mode("x", 9.0, false, "TeX Gyre Heros", TextMode::Plain);
    let (w_plain_raw, _) =
        measure_text_for_mode(styled, 9.0, false, "TeX Gyre Heros", TextMode::Plain);
    assert!(
        (w_typst - w_x).abs() < 1.0,
        "Typst mode should measure `{styled}` (~{w_x:.2}pt), got {w_typst:.2}pt"
    );
    assert!(
        w_plain_raw > w_typst * 5.0,
        "Plain mode should measure raw markup length ({w_plain_raw:.2}pt vs {w_typst:.2}pt)"
    );

    // Plain mode keeps literal `$` signs when measuring `"$5 to $10"`
    let (w_plain_price, _) = measure_text_for_mode(
        "Cost: $5 to $10",
        9.0,
        false,
        "TeX Gyre Heros",
        TextMode::Plain,
    );
    let (w_math_price, _) = measure_text_for_mode(
        "Cost: $5 to $10",
        9.0,
        false,
        "TeX Gyre Heros",
        TextMode::MathText,
    );
    assert!(
        w_plain_price > w_math_price + 3.0,
        "Plain mode keeps both literal `$` glyphs ({w_plain_price:.2}pt > {w_math_price:.2}pt)"
    );

    // Legend box width in Typst mode matches stripped visible text rather than markup syntax
    let mut fig_typst = FigureSpec::subplots(1, 1).with_text_mode(TextMode::Typst);
    fig_typst.axes[0].series.push(line_series(
        vec![0.0, 1.0],
        vec![0.0, 1.0],
        Some("#text(fill: red, weight: \"bold\")[$x$]"),
    ));
    fig_typst.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);

    let mut fig_plain = FigureSpec::subplots(1, 1).with_text_mode(TextMode::Plain);
    fig_plain.axes[0].series.push(line_series(
        vec![0.0, 1.0],
        vec![0.0, 1.0],
        Some("#text(fill: red, weight: \"bold\")[$x$]"),
    ));
    fig_plain.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);

    let lt = solve_layout(&fig_typst).unwrap();
    let lp = solve_layout(&fig_plain).unwrap();
    assert!(
        lp.legends[0].box_rect.width > lt.legends[0].box_rect.width * 2.0,
        "Typst legend ({:.1}pt) should be much narrower than raw Plain legend ({:.1}pt)",
        lt.legends[0].box_rect.width,
        lp.legends[0].box_rect.width
    );
}

#[test]
fn rotated_ylabel_and_xlabel_reserve_rotated_extents_and_stay_in_bounds() {
    let mut fig_vert = FigureSpec::subplots(1, 1);
    fig_vert.size_in = Some((4.8, 3.0));
    fig_vert.axes[0].config.ylabel = Some("HorizontalState".to_string());
    fig_vert.axes[0].config.xlabel = Some("BottomAxisLabel".to_string());
    fig_vert.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 100.0], None));

    let mut fig_rot = fig_vert.clone();
    fig_rot.axes[0].config.ylabel_rotation = Some(0.0);
    fig_rot.axes[0].config.xlabel_rotation = Some(-45.0);

    let lv = solve_layout(&fig_vert).unwrap();
    let lr = solve_layout(&fig_rot).unwrap();

    let ylv = lv.axes[0].ylabel.as_ref().unwrap();
    let ylr = lr.axes[0].ylabel.as_ref().unwrap();
    assert!((ylv.rotation_deg - (-90.0)).abs() < 1e-6);
    assert!(ylr.rotation_deg.abs() < 1e-6);

    // Horizontal ylabel must reserve much wider left gutter than vertical ylabel
    assert!(
        lr.axes[0].plot_box.x > lv.axes[0].plot_box.x + 25.0,
        "horizontal ylabel should push plot_box.x right: vert={:.1}, horiz={:.1}",
        lv.axes[0].plot_box.x,
        lr.axes[0].plot_box.x
    );
    // Horizontal ylabel center must keep its left edge inside canvas (>= 0)
    let (lw, _) = measure_text_for_mode(
        &ylr.text,
        ylr.font_size,
        false,
        lr.theme.font_family_stack().as_ref(),
        fig_rot.text_mode,
    );
    assert!(
        ylr.x - 0.5 * lw >= 0.0,
        "horizontal ylabel left edge clipped: x={:.1}, lw={:.1}",
        ylr.x,
        lw
    );

    // Rotated xlabel must reserve taller bottom gutter than horizontal xlabel
    let xlr = lr.axes[0].xlabel.as_ref().unwrap();
    assert!((xlr.rotation_deg - (-45.0)).abs() < 1e-6);
    assert!(
        lr.axes[0].plot_box.bottom() < lv.axes[0].plot_box.bottom() - 10.0,
        "rotated xlabel should raise plot_box.bottom(): vert={:.1}, rot={:.1}",
        lv.axes[0].plot_box.bottom(),
        lr.axes[0].plot_box.bottom()
    );
}

#[test]
fn explicit_colorbar_ticks_flag_set_when_custom_ticks_provided() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 4.0], vec![0.0, 1.0], None));
    fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Figure,
        side: Side::Right,
        colormap: "Viridis".to_string(),
        vmin: -0.5,
        vmax: 4.5,
        label: None,
        ticks: Some(vec![0.0, 1.0, 2.0, 3.0, 4.0]),
        width_pt: None,
        pad_pt: None,
        extend: ColorbarExtend::Neither,
        inset: None,
        norm: Some(plotato_core::ColorNorm::Boundary(vec![
            -0.5, 0.5, 1.5, 2.5, 3.5, 4.5,
        ])),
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
        id: Some(1),
    });
    let layout = solve_layout(&fig).unwrap();
    assert!(layout.colorbars[0].explicit_ticks);
    assert_eq!(layout.colorbars[0].ticks.major.len(), 5);
}

#[test]
fn span_labels_preserve_uniform_rotations_and_keep_mismatched_rotations_separate() {
    // Uniform rotated labels on a 2x2 grid collapse cleanly with preserved rotation and gutter
    let mut fig = FigureSpec::subplots(2, 2);
    fig.size_in = Some((6.0, 4.5));
    for ax in &mut fig.axes {
        ax.config.xlabel = Some("SharedXLabel".to_string());
        ax.config.xlabel_rotation = Some(-30.0);
        ax.config.ylabel = Some("SharedYLabel".to_string());
        ax.config.ylabel_rotation = Some(0.0);
        ax.series
            .push(line_series(vec![0.0, 1.0], vec![0.0, 10.0], None));
    }

    let mut fig_default_rot = fig.clone();
    for ax in &mut fig_default_rot.axes {
        ax.config.xlabel_rotation = None;
        ax.config.ylabel_rotation = None;
    }

    let l_rot = solve_layout(&fig).unwrap();
    let l_def = solve_layout(&fig_default_rot).unwrap();

    let sx = l_rot
        .span_labels
        .iter()
        .find(|l| l.text == "SharedXLabel")
        .expect("expected collapsed spanning xlabel");
    let sy = l_rot
        .span_labels
        .iter()
        .find(|l| l.text == "SharedYLabel")
        .expect("expected collapsed spanning ylabel");
    assert!((sx.rotation_deg - (-30.0)).abs() < 1e-6);
    assert!(sy.rotation_deg.abs() < 1e-6);
    // Horizontal spanning ylabel must reserve wider left gutter than vertical spanning ylabel
    assert!(
        l_rot.axes[0].plot_box.x > l_def.axes[0].plot_box.x + 20.0,
        "horizontal spanning ylabel should widen left gutter: rot={:.1}, def={:.1}",
        l_rot.axes[0].plot_box.x,
        l_def.axes[0].plot_box.x
    );
    // Tilted spanning xlabel must reserve taller bottom gutter
    assert!(
        l_rot.axes[2].plot_box.bottom() < l_def.axes[2].plot_box.bottom() - 8.0,
        "tilted spanning xlabel should raise bottom edge: rot={:.1}, def={:.1}",
        l_rot.axes[2].plot_box.bottom(),
        l_def.axes[2].plot_box.bottom()
    );

    // Mismatched per-axis rotations must NOT collapse into a single span label
    let mut fig_mismatch = fig.clone();
    fig_mismatch.axes[2].config.xlabel_rotation = Some(0.0);
    fig_mismatch.axes[3].config.xlabel_rotation = Some(-30.0);
    fig_mismatch.axes[0].config.ylabel_rotation = Some(0.0);
    fig_mismatch.axes[2].config.ylabel_rotation = Some(-90.0);
    let l_mis = solve_layout(&fig_mismatch).unwrap();
    assert!(
        !l_mis.span_labels.iter().any(|l| l.text == "SharedXLabel"),
        "mismatched xlabel rotations must not collapse"
    );
    assert!(
        !l_mis.span_labels.iter().any(|l| l.text == "SharedYLabel"),
        "mismatched ylabel rotations must not collapse"
    );
    assert!(l_mis.axes[2].xlabel.as_ref().unwrap().rotation_deg.abs() < 1e-6);
    assert!((l_mis.axes[3].xlabel.as_ref().unwrap().rotation_deg - (-30.0)).abs() < 1e-6);
    assert!(l_mis.axes[0].ylabel.as_ref().unwrap().rotation_deg.abs() < 1e-6);
    assert!((l_mis.axes[2].ylabel.as_ref().unwrap().rotation_deg - (-90.0)).abs() < 1e-6);
}

#[test]
fn share_group_preserves_exact_shared_bounds_with_twins_and_bars_in_unshared_plate() {
    let mut shared = FigureSpec::subplots(2, 1);
    shared.grid.share_x = ShareMode::Auto;
    shared.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
    let mut twin = AxesSpec::new(2, shared.axes[0].cell);
    twin.series
        .push(line_series(vec![100.0, 200.0], vec![1.0, 2.0], None));
    shared.axes[0].twin_x = Some(Box::new(twin));
    shared.axes[1]
        .series
        .push(line_series(vec![4.0, 5.0], vec![0.0, 1.0], None));

    let mut other = FigureSpec::subplots(1, 1);
    other.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));

    let src_layout = solve_layout(&shared).unwrap();
    let composed = plotato_core::compose_h(
        &[&shared, &other],
        None,
        &plotato_core::ComposeOptions::default(),
    )
    .unwrap();
    let comp_layout = solve_layout(&composed).unwrap();

    assert_eq!(comp_layout.axes[0].x_bounds, src_layout.axes[0].x_bounds);
    assert_eq!(comp_layout.axes[1].x_bounds, src_layout.axes[1].x_bounds);
    assert_eq!(comp_layout.axes[0].x_bounds, (-10.0, 210.0));
    // Unrelated sibling keeps independent bounds
    assert_ne!(comp_layout.axes[2].x_bounds, (-10.0, 210.0));
}

#[test]
fn inset_title_align_and_extra_titles_use_exact_box_anchors() {
    let mut fig = FigureSpec::subplots(1, 1).with_size_in(6.0, 4.0);
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));

    let cell = fig.axes[0].cell;
    let make_inset = |id: usize, bounds: [f64; 4], align: TextAlign, title: &str| {
        let mut ax = AxesSpec::new(id, cell);
        ax.config.title = Some(title.to_string());
        ax.config.title_align = align;
        ax.config.ltitle = Some("L".to_string());
        ax.config.rtitle = Some("R".to_string());
        ax.config.ultitle = Some("UL".to_string());
        InsetSpec {
            bounds_frac: bounds,
            bounds_in_figure: false,
            is_figure_artist_overlay: false,
            is_positioned_axes: false,
            indicate_zoom: false,
            indicator_color: plotato_style::Color::BLACK,
            indicator_linewidth: None,
            indicator_facecolor: None,
            indicator_dashed: false,
            axes: Box::new(ax),
        }
    };

    fig.axes[0].insets.push(make_inset(
        10,
        [0.05, 0.55, 0.4, 0.35],
        TextAlign::Left,
        "Left Inset",
    ));
    fig.axes[0].insets.push(make_inset(
        11,
        [0.55, 0.55, 0.4, 0.35],
        TextAlign::Center,
        "Center Inset",
    ));
    fig.axes[0].insets.push(make_inset(
        12,
        [0.55, 0.08, 0.4, 0.35],
        TextAlign::Right,
        "Right Inset",
    ));

    let layout = solve_layout(&fig).unwrap();
    let ins_left = &layout.axes[0].insets[0].axes;
    let ins_center = &layout.axes[0].insets[1].axes;
    let ins_right = &layout.axes[0].insets[2].axes;

    let tl = ins_left.title.as_ref().unwrap();
    assert_eq!(tl.align, TextAlign::Left);
    assert!(
        (tl.x - ins_left.plot_box.x).abs() < 1e-6,
        "left-aligned inset title x={} must equal plot_box.x={}",
        tl.x,
        ins_left.plot_box.x
    );

    let tc = ins_center.title.as_ref().unwrap();
    assert_eq!(tc.align, TextAlign::Center);
    assert!((tc.x - ins_center.plot_box.center_x()).abs() < 1e-6);

    let tr = ins_right.title.as_ref().unwrap();
    assert_eq!(tr.align, TextAlign::Right);
    assert!((tr.x - ins_right.plot_box.right()).abs() < 1e-6);

    assert_eq!(ins_left.extra_titles.len(), 3);
    assert_eq!(ins_left.extra_titles[0].text, "L");
    assert!((ins_left.extra_titles[0].x - ins_left.plot_box.x).abs() < 1e-6);
    assert_eq!(ins_left.extra_titles[0].align, TextAlign::Left);
    assert_eq!(ins_left.extra_titles[1].text, "R");
    assert!((ins_left.extra_titles[1].x - ins_left.plot_box.right()).abs() < 1e-6);
    assert_eq!(ins_left.extra_titles[1].align, TextAlign::Right);
    assert_eq!(ins_left.extra_titles[2].text, "UL");
}

#[test]
fn unclipped_outside_annotation_reserves_layout_margin_and_clipped_does_not() {
    use plotato_core::AnnotationSpec;

    let make_ann =
        |x: f64, y: f64, align: TextAlign, in_axes_fraction: bool, clip_on: Option<bool>| {
            AnnotationSpec {
                text: "OUTSIDE_TEXT_MARKER".to_string(),
                x,
                y,
                color: Some(Color::BLACK),
                font_size: Some(9.0),
                align,
                valign: Default::default(),
                font_weight: Default::default(),
                italic: false,
                linespacing: None,
                in_axes_fraction,
                rotation_deg: 0.0,
                border_color: None,
                border_width: 0.0,
                bbox_facecolor: None,
                bbox_edgecolor: None,
                bbox_pad: 0.0,
                bbox_radius_pt: None,
                bbox_linewidth: None,
                clip_on,
            }
        };

    let mut base = FigureSpec::subplots(1, 1);
    base.size_in = Some((4.0, 2.5));
    base.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 3.0], None));
    let base_lay = solve_layout(&base).unwrap();

    // Right outside (axes fraction, clip_on=False)
    let mut right_fig = base.clone();
    right_fig.axes[0]
        .annotations
        .push(make_ann(1.05, 0.5, TextAlign::Left, true, Some(false)));
    let right_lay = solve_layout(&right_fig).unwrap();
    let rpb = right_lay.axes[0].plot_box;
    let (tw, _) = plotato_style::estimate_text_size("OUTSIDE_TEXT_MARKER", 9.0, false);
    assert!(
        rpb.x + 1.05 * rpb.width + tw <= right_lay.figure_width_pt,
        "right outside text must fit inside figure width"
    );

    // Left outside (axes fraction, clip_on=False)
    let mut left_fig = base.clone();
    left_fig.axes[0]
        .annotations
        .push(make_ann(-0.08, 0.5, TextAlign::Right, true, Some(false)));
    let left_lay = solve_layout(&left_fig).unwrap();
    let lpb = left_lay.axes[0].plot_box;
    assert!(
        lpb.x - 0.08 * lpb.width - tw >= 0.0,
        "left outside text must fit inside figure left bound"
    );

    // Top outside (axes fraction, clip_on=False)
    let mut top_fig = base.clone();
    top_fig.axes[0]
        .annotations
        .push(make_ann(0.5, 1.18, TextAlign::Center, true, Some(false)));
    let top_lay = solve_layout(&top_fig).unwrap();
    assert!(
        top_lay.axes[0].plot_box.y > base_lay.axes[0].plot_box.y + 8.0,
        "top outside text must expand top margin"
    );

    // Bottom outside (axes fraction, clip_on=False)
    let mut bot_fig = base.clone();
    bot_fig.axes[0]
        .annotations
        .push(make_ann(0.5, -0.25, TextAlign::Center, true, Some(false)));
    let bot_lay = solve_layout(&bot_fig).unwrap();
    assert!(
        bot_lay.axes[0].plot_box.bottom() < base_lay.axes[0].plot_box.bottom() - 8.0,
        "bottom outside text must expand bottom margin"
    );

    // Data coordinates outside xlim with clip_on=False
    let mut data_fig = base.clone();
    data_fig.axes[0].config.xlim = Some((0.0, 2.0));
    data_fig.axes[0]
        .annotations
        .push(make_ann(2.2, 2.0, TextAlign::Left, false, Some(false)));
    let data_lay = solve_layout(&data_fig).unwrap();
    assert!(
        data_lay.axes[0].plot_box.width < base_lay.axes[0].plot_box.width - 20.0,
        "data-coordinate clip_on=False annotation outside xlim must reserve margin"
    );

    // clip_on=True must NOT alter layout margins
    let mut clipped_fig = base.clone();
    clipped_fig.axes[0]
        .annotations
        .push(make_ann(1.05, 0.5, TextAlign::Left, true, Some(true)));
    let clipped_lay = solve_layout(&clipped_fig).unwrap();
    assert!(
        (clipped_lay.axes[0].plot_box.width - base_lay.axes[0].plot_box.width).abs() < 1e-6,
        "clip_on=True annotation must not change plot_box width"
    );
}
