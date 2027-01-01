use super::*;

#[test]
fn all_legend_locations_and_colorbar_sides() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
    let entry = LegendEntry {
        label: "Curve".into(),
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
    };
    let locs = [
        LegendLocation::UpperRight,
        LegendLocation::UpperLeft,
        LegendLocation::LowerLeft,
        LegendLocation::LowerRight,
        LegendLocation::UpperCenter,
        LegendLocation::LowerCenter,
        LegendLocation::OuterTop,
        LegendLocation::OuterBottom,
        LegendLocation::OuterLeft,
        LegendLocation::OuterRight,
    ];
    for loc in locs {
        fig.guides.push(GuideSpec::Legend {
            target: GuideTarget::Axes(0),
            loc,
            entries: vec![entry.clone()],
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
    }
    for side in [Side::Left, Side::Right, Side::Top, Side::Bottom] {
        fig.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Figure,
            side,
            colormap: "Fire".into(),
            vmin: 0.0,
            vmax: 1.0,
            label: Some("Z".into()),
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
    }
    let layout = solve_layout(&fig).unwrap();
    let fig_rect = Rect::new(0.0, 0.0, layout.figure_width_pt, layout.figure_height_pt);
    assert_eq!(layout.legends.len(), 10);
    assert_eq!(layout.colorbars.len(), 4);
    for leg in &layout.legends {
        assert!(rect_contains(fig_rect, leg.box_rect));
    }
    for cb in &layout.colorbars {
        assert!(rect_contains(fig_rect, cb.bar_rect));
        assert!(!rects_overlap(layout.axes[0].plot_box, cb.bar_rect));
    }
    // Check horizontal vs vertical colorbars
    assert!(!layout.colorbars[0].horizontal); // Left
    assert!(!layout.colorbars[1].horizontal); // Right
    assert!(layout.colorbars[2].horizontal); // Top
    assert!(layout.colorbars[3].horizontal); // Bottom
}

#[test]
fn share_modes_all_row_col_none_and_scale_mismatch() {
    // ShareMode::All across 2x2 with matching linear scale
    let mut fig = FigureSpec::subplots(2, 2);
    fig.grid.share_x = ShareMode::All;
    fig.grid.share_y = ShareMode::All;
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 2.0], vec![0.0, 5.0], None));
    fig.axes[3]
        .series
        .push(line_series(vec![0.0, 10.0], vec![-5.0, 15.0], None));
    let l_all = solve_layout(&fig).unwrap();
    for ax in &l_all.axes {
        assert_eq!(ax.x_bounds, l_all.axes[0].x_bounds);
        assert_eq!(ax.y_bounds, l_all.axes[0].y_bounds);
    }
    assert!(!l_all.axes[0].show_x_ticklabels);
    assert!(l_all.axes[0].show_y_ticklabels);
    assert!(!l_all.axes[1].show_x_ticklabels);
    assert!(!l_all.axes[1].show_y_ticklabels);
    assert!(l_all.axes[2].show_x_ticklabels);
    assert!(l_all.axes[2].show_y_ticklabels);
    assert!(l_all.axes[3].show_x_ticklabels);
    assert!(!l_all.axes[3].show_y_ticklabels);

    // Scale mismatch prevents sharing between Linear and Log
    fig.axes[1].config.yscale = ScaleKind::Log { base: 10.0 };
    fig.axes[1]
        .series
        .push(line_series(vec![1.0, 2.0], vec![10.0, 100.0], None));
    let l_mismatch = solve_layout(&fig).unwrap();
    assert!(l_mismatch.axes[1].y_bounds.0 > 0.0);
    assert!(l_mismatch.axes[0].y_bounds.0 < 0.0);

    // ShareMode::None shows all tick labels and keeps bounds independent
    let mut fig_none = FigureSpec::subplots(1, 2);
    fig_none.grid.share_x = ShareMode::None;
    fig_none.grid.share_y = ShareMode::None;
    fig_none.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 2.0], None));
    fig_none.axes[1]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 10.0], None));
    let l_none = solve_layout(&fig_none).unwrap();
    assert!(l_none.axes[0].show_y_ticklabels);
    assert!(l_none.axes[1].show_y_ticklabels);
    assert!(l_none.axes[1].y_bounds.1 > l_none.axes[0].y_bounds.1);
}

#[test]
fn symlog_categorical_datetime_and_stacked_right_guides() {
    let mut fig = FigureSpec::subplots(1, 3);
    fig.grid.share_x = ShareMode::None;
    fig.grid.share_y = ShareMode::None;

    fig.axes[0].config.yscale = ScaleKind::Symlog {
        linthresh: 1.0,
        linscale: 1.0,
        base: 10.0,
    };
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![-100.0, 100.0], None));

    fig.axes[1].config.xscale =
        ScaleKind::Categorical(vec!["Spring".into(), "Summer".into(), "Autumn".into()]);
    fig.axes[2].config.xscale = ScaleKind::DateTime;
    fig.axes[2].series.push(line_series(
        vec![1_700_000_000.0, 1_700_086_400.0],
        vec![1.0, 2.0],
        None,
    ));

    // Stack two right colorbars + one right outer legend on Axes(2)
    fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Axes(2),
        side: Side::Right,
        colormap: "Fire".into(),
        vmin: 0.0,
        vmax: 1.0,
        label: Some("CB 1".into()),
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
    fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Figure,
        side: Side::Right,
        colormap: "Ice".into(),
        vmin: -1.0,
        vmax: 1.0,
        label: Some("CB 2".into()),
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
        target: GuideTarget::Figure,
        loc: LegendLocation::OuterRight,
        entries: vec![LegendEntry {
            label: "Series".into(),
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

    let layout = solve_layout(&fig).unwrap();
    // Symlog symmetric bounds
    assert!((layout.axes[0].y_bounds.0 + layout.axes[0].y_bounds.1).abs() < 1e-6);
    assert!(layout.axes[0].y_bounds.1 > 100.0);
    // Categorical ticks
    assert_eq!(layout.axes[1].x_ticks.major.len(), 3);
    assert_eq!(layout.axes[1].x_ticks.major[1].label, "Summer");
    // Stacked right guides do not overlap each other or plot_box
    let cb1 = layout.colorbars[0].bar_rect;
    let cb2 = layout.colorbars[1].bar_rect;
    let leg = layout.legends[0].box_rect;
    assert!(!rects_overlap(cb1, cb2));
    assert!(!rects_overlap(cb2, leg));
    assert!(!rects_overlap(cb1, leg));
    assert!(cb1.right() < cb2.x);
    assert!(cb2.right() < leg.x);
    assert!(leg.right() <= layout.figure_width_pt + 1e-6);
}

#[test]
fn regression_aspect_rotated_ticks_boxplot_fliers_and_wide_suptitle() {
    // 1. BoxPlot with show_fliers = false and constant-IQR group + far flier
    let mut fig_box = FigureSpec::subplots(1, 1);
    fig_box.axes[0].series.push(SeriesSpec::BoxPlot {
        groups: vec![BoxGroupData {
            label: None,
            values: vec![5.0, 5.0, 5.0, 5.0, 500.0],
        }],
        positions: vec![0.0],
        width: 0.5,
        horizontal: false,
        show_fliers: false,
        show_means: false,
        color: Color::BLACK,
        edgecolor: Color::BLACK,
        alpha: 1.0,
        label: None,
        hatch: HatchPattern::None,
        zorder: 1,
    });
    let lb = solve_layout(&fig_box).unwrap();
    assert!(
        lb.axes[0].y_bounds.1 < 20.0,
        "far flier leaked into bounds: {:?}",
        lb.axes[0].y_bounds
    );

    // 2. AxesConfig::aspect = Some(1.0) enforces equal data-unit scaling
    let mut fig_eq = FigureSpec::subplots(1, 1);
    fig_eq.axes[0].config.xlim = Some((0.0, 10.0));
    fig_eq.axes[0].config.ylim = Some((0.0, 5.0));
    fig_eq.axes[0].config.aspect = Some(1.0);
    let leq = solve_layout(&fig_eq).unwrap();
    let pb = leq.axes[0].plot_box;
    let dx_per_unit = pb.width / 10.0;
    let dy_per_unit = pb.height / 5.0;
    assert!(
        (dx_per_unit - dy_per_unit).abs() < 1e-6,
        "aspect=1.0 violated: dx={dx_per_unit}, dy={dy_per_unit}"
    );

    // 3. Rotated x-tick labels increase bottom margin so xlabel never collides
    let mut fig_rot0 = FigureSpec::subplots(1, 1);
    fig_rot0.axes[0].config.xscale = ScaleKind::Categorical(vec![
        "Condition Alpha".into(),
        "Condition Beta".into(),
        "Condition Gamma".into(),
    ]);
    fig_rot0.axes[0].config.xlabel = Some("Experiment Group".into());
    let mut fig_rot90 = fig_rot0.clone();
    fig_rot90.axes[0].config.tick_rotation_x = 90.0;
    let l0 = solve_layout(&fig_rot0).unwrap();
    let l90 = solve_layout(&fig_rot90).unwrap();
    let gap0 = l0.axes[0].xlabel.as_ref().unwrap().y - l0.axes[0].plot_box.bottom();
    let gap90 = l90.axes[0].xlabel.as_ref().unwrap().y - l90.axes[0].plot_box.bottom();
    assert!(
        gap90 > gap0 + 20.0,
        "90-deg rotated tick labels should push xlabel down: gap0={gap0}, gap90={gap90}"
    );

    // 4. Wide suptitle stays clamped within canvas bounds
    let mut fig_wide_sup = FigureSpec::subplots(1, 1);
    fig_wide_sup.suptitle = Some(
        "An Extraordinarily Long Scientific Figure Suptitle Spanning Far Beyond a Single Axis"
            .into(),
    );
    let ls = solve_layout(&fig_wide_sup).unwrap();
    let sup = ls.suptitle.as_ref().unwrap();
    let (sw, sh) = plotato_style::measure_text_size_for_family(
        &sup.text,
        sup.font_size,
        true,
        fig_wide_sup.theme.primary_font_family(),
    );
    assert!(sup.x - 0.5 * sw >= -1e-6);
    assert!(sup.x + 0.5 * sw <= ls.figure_width_pt + 1e-6);
    assert!(sup.y - 0.5 * sh >= 0.0);
}
