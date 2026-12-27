use super::*;

#[test]
fn colorbar_fine_styling_label_loc_tick_len_minor_and_extend_rect() {
    use plotato_core::GuideAlign;
    use plotato_style::{FontWeight, TickDirection};
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], Some("A")));
    fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Axes(0),
        side: Side::Top,
        colormap: "Viridis".to_string(),
        vmin: 0.0,
        vmax: 10.0,
        label: Some("Temperature (K)".to_string()),
        ticks: Some(vec![0.0, 5.0, 10.0]),
        width_pt: Some(10.0),
        pad_pt: Some(6.0),
        extend: ColorbarExtend::Both,
        inset: None,
        norm: None,
        length_frac: None,
        draw_edges: false,
        reverse: false,
        tick_loc: Some(Side::Bottom),
        locator: None,
        formatter: None,
        align: GuideAlign::Center,
        tick_len_pt: Some(0.0),
        tick_dir: Some(TickDirection::In),
        minor_ticks: true,
        label_loc: Some(Side::Top),
        label_weight: Some(FontWeight::Bold),
        label_rotation: Some(0.0),
        extend_size_pt: Some(9.0),
        extend_rect: true,
        label_size: None,
        tick_label_size: None,
        id: None,
    });

    let layout = solve_layout(&fig).unwrap();
    let cb = &layout.colorbars[0];
    let pb = layout.axes[0].plot_box;

    // Label sits ABOVE the top colorbar while ticks sit BELOW the bar (between bar and plot_box)
    let lbl = cb.label.as_ref().expect("colorbar label");
    assert!(lbl.y < cb.bar_rect.y, "label should be above bar_rect");
    assert!(
        cb.bar_rect.bottom() < pb.y - 6.0,
        "space must be reserved between bar and axes for bottom ticks"
    );
    assert_eq!(lbl.weight, FontWeight::Bold);
    assert!((lbl.rotation_deg - 0.0).abs() < 1e-9);
    assert_eq!(cb.tick_len_pt, Some(0.0));
    assert_eq!(cb.tick_dir, Some(TickDirection::In));
    assert!(cb.minor_ticks);
    assert!(
        !cb.ticks.minor.is_empty(),
        "minor ticks should be synthesized for custom ticks"
    );
    assert_eq!(cb.extend_size_pt, Some(9.0));
    assert!(cb.extend_rect);
    // Label stays inside canvas top bound
    assert!(lbl.y > 0.0);
}

#[test]
fn gridspec_align_labels_aligns_row_xlabels_and_col_ylabels() {
    let mut fig = FigureSpec::subplots(2, 2);
    fig.grid.share_x = ShareMode::None;
    fig.grid.share_y = ShareMode::None;
    fig.grid.span_x = false;
    fig.grid.span_y = false;
    fig.grid.align_labels = true;

    // Top-left: short y-tick labels; Bottom-left: wide y-tick labels
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
    fig.axes[0].config.ylabel = Some("Y0".to_string());
    fig.axes[0].config.xlabel = Some("X0".to_string());

    fig.axes[1]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
    fig.axes[1].config.xlabel = Some("X1".to_string());
    fig.axes[1].config.tick_rotation_x = 45.0; // taller x-tick labels on right subplot in row 0

    fig.axes[2]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 100000.0], None));
    fig.axes[2].config.ylabel = Some("Y2".to_string());
    fig.axes[2].config.xlabel = Some("X2".to_string());

    fig.axes[3]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
    fig.axes[3].config.xlabel = Some("X3".to_string());
    fig.axes[3].config.tick_rotation_x = 60.0; // taller x-tick labels on right subplot in row 1

    let layout = solve_layout(&fig).unwrap();

    // Row 0 x-labels share exact same y; Row 1 x-labels share exact same y
    let xl0 = layout.axes[0].xlabel.as_ref().unwrap();
    let xl1 = layout.axes[1].xlabel.as_ref().unwrap();
    assert!((xl0.y - xl1.y).abs() < 1e-6);

    let xl2 = layout.axes[2].xlabel.as_ref().unwrap();
    let xl3 = layout.axes[3].xlabel.as_ref().unwrap();
    assert!((xl2.y - xl3.y).abs() < 1e-6);

    // Col 0 y-labels share exact same x (aligned to leftmost label x)
    let yl0 = layout.axes[0].ylabel.as_ref().unwrap();
    let yl2 = layout.axes[2].ylabel.as_ref().unwrap();
    assert!((yl0.x - yl2.x).abs() < 1e-6);
}

#[test]
fn panel_share_false_keeps_independent_limits() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 10.0], vec![0.0, 100.0], None));

    let mut shared_panel = AxesSpec::new(10, fig.axes[0].cell);
    shared_panel
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 5.0], None));
    fig.axes[0].panels.push(PanelSpec {
        side: Side::Right,
        width_pt: 28.0,
        pad_pt: 4.0,
        axes: Box::new(shared_panel),
        share: true,
    });

    let mut unshared_panel = AxesSpec::new(11, fig.axes[0].cell);
    unshared_panel
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 5.0], None));
    fig.axes[0].panels.push(PanelSpec {
        side: Side::Right,
        width_pt: 28.0,
        pad_pt: 4.0,
        axes: Box::new(unshared_panel),
        share: false,
    });

    let layout = solve_layout(&fig).unwrap();
    let host = &layout.axes[0];
    let p_shared = &host.panels[0].axes;
    let p_unshared = &host.panels[1].axes;

    assert_eq!(p_shared.y_bounds, host.y_bounds);
    assert_ne!(p_unshared.y_bounds, host.y_bounds);
    assert!(
        p_unshared.y_bounds.1 < 10.0,
        "unshared panel keeps its own data range (~0..5)"
    );
}

#[test]
fn legend_tuple_fancybox_shadow_and_axes_styling_propagate() {
    use plotato_core::GuideAlign;
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], Some("A")));
    fig.axes[0].config.title = Some("Styled Title".to_string());
    fig.axes[0].config.xtick_len_pt = Some(7.0);
    fig.axes[0].config.ytick_len_pt = Some(0.0);
    fig.axes[0].config.xtick_width_pt = Some(1.5);
    fig.axes[0].config.ytick_width_pt = Some(0.8);
    fig.axes[0].config.title_pad_pt = Some(14.0);
    fig.axes[0].config.title_border = true;
    fig.axes[0].config.title_bbox = true;
    fig.axes[0].config.abc_border = true;
    fig.axes[0].config.abc_bbox = true;

    fig.guides.push(GuideSpec::Legend {
        target: GuideTarget::Axes(0),
        loc: LegendLocation::UpperRight,
        entries: vec![LegendEntry {
            label: "Band + Mean".to_string(),
            color: Color::BLACK,
            kind: LegendSwatchKind::Tuple(vec![
                LegendEntry {
                    label: String::new(),
                    color: Color::from_rgba8(60, 120, 200, 128),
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
                    label: String::new(),
                    color: Color::from_rgba8(60, 120, 200, 255),
                    kind: LegendSwatchKind::Line {
                        linewidth: 1.5,
                        linestyle: LineStyle::Solid,
                        marker: MarkerShape::Circle,
                    },
                    markersize: Some(4.0),
                    edgecolor: None,
                    hatch: None,
                    markerfacecolor: None,
                    markeredgewidth: None,
                    text_color: None,
                    entry_id: None,
                    source: None,
                },
            ]),
            markersize: None,
            edgecolor: None,
            hatch: None,
            markerfacecolor: None,
            markeredgewidth: None,
            text_color: None,
            entry_id: None,
            source: None,
        }],
        title: Some("Tuple Legend".to_string()),
        ncols: None,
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
        fancybox: Some(true),
        shadow: true,
        columnspacing_pt: None,
        pad_pt: None,
        bbox_to_anchor: None,
        bbox_to_anchor_size: None,
        label_color: None,
        title_color: None,
        id: None,
    });

    let layout = solve_layout(&fig).unwrap();
    let ax = &layout.axes[0];
    assert_eq!(ax.xtick_len_pt, Some(7.0));
    assert_eq!(ax.ytick_len_pt, Some(0.0));
    assert_eq!(ax.xtick_width_pt, Some(1.5));
    assert_eq!(ax.ytick_width_pt, Some(0.8));
    assert!(ax.title_border);
    assert!(ax.title_bbox);
    assert!(ax.abc_border);
    assert!(ax.abc_bbox);

    let leg = &layout.legends[0];
    assert!(leg.fancybox);
    assert!(leg.shadow);
    assert_eq!(leg.items.len(), 1);
    match &leg.items[0].entry.kind {
        LegendSwatchKind::Tuple(subs) => assert_eq!(subs.len(), 2),
        other => panic!("expected Tuple swatch, got {other:?}"),
    }
}

#[test]
fn panel_padding_uniform_all_four_sides_and_shared_ticks() {
    let mut fig = FigureSpec::subplots(1, 1);
    let ax = &mut fig.axes[0];
    ax.config.xlim = Some((0.0, 1.0));
    ax.config.ylim = Some((0.0, 1.0));
    let default_pad = fig.theme.panel_pad_em * fig.theme.font_size;

    for (id, side) in [
        (10, Side::Left),
        (11, Side::Right),
        (12, Side::Top),
        (13, Side::Bottom),
    ] {
        let mut pax = AxesSpec::new(id, ax.cell);
        pax.config.xlim = Some((0.0, 1.0));
        pax.config.ylim = Some((0.0, 1.0));
        ax.panels.push(PanelSpec {
            side,
            width_pt: 36.0,
            pad_pt: default_pad,
            axes: Box::new(pax),
            share: true,
        });
    }

    let layout = solve_layout(&fig).unwrap();
    let host = &layout.axes[0];
    let left_gap = host.plot_box.x - host.panels[0].axes.plot_box.right();
    let right_gap = host.panels[1].axes.plot_box.x - host.plot_box.right();
    let top_gap = host.plot_box.y - host.panels[2].axes.plot_box.bottom();
    let bottom_gap = host.panels[3].axes.plot_box.y - host.plot_box.bottom();

    // All 4 sides get adequate clearance (>= 9pt) so corner tick labels never collide
    assert!(left_gap >= 9.0, "left_gap={left_gap}");
    assert!(right_gap >= 9.0, "right_gap={right_gap}");
    assert!(top_gap >= 12.0, "top_gap={top_gap}");
    assert!(bottom_gap >= 12.0, "bottom_gap={bottom_gap}");
    // Symmetric horizontal and vertical gaps
    assert!((left_gap - right_gap).abs() < 1e-6);
    assert!((top_gap - bottom_gap).abs() < 1e-6);

    // Shared axes ticks match host 0.2-step ticks; narrow axes get [0, 0.5, 1]
    assert_eq!(host.panels[0].axes.y_ticks.major.len(), 6);
    assert_eq!(host.panels[1].axes.y_ticks.major.len(), 6);
    assert_eq!(host.panels[2].axes.x_ticks.major.len(), 6);
    assert_eq!(host.panels[3].axes.x_ticks.major.len(), 6);
    assert_eq!(host.panels[1].axes.x_ticks.major.len(), 3);
    assert_eq!(host.panels[2].axes.y_ticks.major.len(), 3);
}

#[test]
fn top_right_tick_label_sharing_and_interior_axis_label_suppression() {
    // 1. Sparse 3x3 grid matching UltraPlot test_label_sharing_top_right[layout1]
    // [[1, 6, 2], [0, 3, 0], [4, 0, 5]]
    let mut fig = FigureSpec::subplots(1, 1);
    fig.grid.nrows = 3;
    fig.grid.ncols = 3;
    fig.grid.width_ratios = vec![1.0, 1.0, 1.0];
    fig.grid.height_ratios = vec![1.0, 1.0, 1.0];
    let cells = [
        (0, 0), // idx 0 -> subplot 1
        (0, 1), // idx 1 -> subplot 6
        (0, 2), // idx 2 -> subplot 2
        (1, 1), // idx 3 -> subplot 3
        (2, 0), // idx 4 -> subplot 4
        (2, 2), // idx 5 -> subplot 5
    ];
    fig.axes = cells
        .iter()
        .enumerate()
        .map(|(id, &(r, c))| {
            let mut ax = AxesSpec::new(
                id,
                GridCell {
                    row: r,
                    col: c,
                    rowspan: 1,
                    colspan: 1,
                },
            );
            ax.config.x_tick_loc = Some(Side::Top);
            ax.config.y_tick_loc = Some(Side::Right);
            ax.config.xlabel = Some("xlabel".to_string());
            ax.config.ylabel = Some("ylabel".to_string());
            ax
        })
        .collect();

    let layout = solve_layout(&fig).unwrap();
    // Top border subplots (1, 6, 2) show top tick labels; lower ones (3, 4, 5) hide them
    assert!(layout.axes[0].show_x_ticklabels);
    assert!(layout.axes[1].show_x_ticklabels);
    assert!(layout.axes[2].show_x_ticklabels);
    assert!(!layout.axes[3].show_x_ticklabels);
    assert!(!layout.axes[4].show_x_ticklabels);
    assert!(!layout.axes[5].show_x_ticklabels);

    // Right border subplots (2, 3, 5) show right tick labels; left ones (1, 6, 4) hide them
    assert!(!layout.axes[0].show_y_ticklabels);
    assert!(!layout.axes[1].show_y_ticklabels);
    assert!(layout.axes[2].show_y_ticklabels);
    assert!(layout.axes[3].show_y_ticklabels);
    assert!(!layout.axes[4].show_y_ticklabels);
    assert!(layout.axes[5].show_y_ticklabels);

    // 2. share=1 ("labels") and share=2 ("limits") suppress interior xlabel/ylabel
    // while keeping all tick labels visible (both with span=true and span=false)
    for (share_lvl, span) in [(1u8, true), (2u8, true), (1u8, false), (2u8, false)] {
        let mut f = FigureSpec::subplots(2, 2);
        f.grid.share_x_level = Some(share_lvl);
        f.grid.share_y_level = Some(share_lvl);
        f.grid.span_x = span;
        f.grid.span_y = span;
        for ax in &mut f.axes {
            ax.config.xlabel = Some("X".to_string());
            ax.config.ylabel = Some("Y".to_string());
            ax.series.push(line_series(vec![0.0], vec![0.0], None));
        }
        let l = solve_layout(&f).unwrap();
        // All tick labels remain visible at share=1 and share=2
        for ax_l in &l.axes {
            assert!(ax_l.show_x_ticklabels);
            assert!(ax_l.show_y_ticklabels);
        }
        // Single point at (0, 0) pads to [-0.05, 0.05]
        assert!((l.axes[0].x_bounds.0 - (-0.05)).abs() < 1e-9);
        assert!((l.axes[0].x_bounds.1 - 0.05).abs() < 1e-9);

        // Top row xlabels & right column ylabels always suppressed
        assert!(l.axes[0].xlabel.is_none());
        assert!(l.axes[1].xlabel.is_none());
        assert!(l.axes[1].ylabel.is_none());
        assert!(l.axes[3].ylabel.is_none());
        if span {
            assert_eq!(l.span_labels.len(), 2);
            assert!(l.axes[2].xlabel.is_none());
            assert!(l.axes[3].xlabel.is_none());
            assert!(l.axes[0].ylabel.is_none());
            assert!(l.axes[2].ylabel.is_none());
        } else {
            assert!(l.span_labels.is_empty());
            assert!(l.axes[2].xlabel.is_some());
            assert!(l.axes[3].xlabel.is_some());
            assert!(l.axes[0].ylabel.is_some());
            assert!(l.axes[2].ylabel.is_some());
        }
    }
}

#[test]
fn abc_per_axes_template_increment_and_title_deflection() {
    // 1. Per-axes abc_override="a." increments a., b. (test_outer_labels #103)
    let mut fig = FigureSpec::subplots(1, 2);
    fig.axes[0].config.abc_override = Some("a.".to_string());
    fig.axes[0].config.abc_loc_override = Some(AbcLocation::OuterLeft);
    fig.axes[0].config.title = Some("testing".to_string());
    fig.axes[1].config.abc_override = Some("a.".to_string());
    fig.axes[1].config.abc_loc_override = Some(AbcLocation::OuterRight);
    fig.axes[1].config.title = Some("testing".to_string());

    let layout = solve_layout(&fig).unwrap();
    assert_eq!(layout.axes[0].abc_label.as_ref().unwrap().text, "a.");
    assert_eq!(layout.axes[1].abc_label.as_ref().unwrap().text, "b.");

    // 2. Title deflection below top panel + non-overlapping abc/title + panel extra_titles (#162)
    let mut fig2 = FigureSpec::subplots(1, 1);
    let ax = &mut fig2.axes[0];
    ax.config.abc_override = Some("A.".to_string());
    ax.config.title = Some("Title".to_string());
    ax.config.title_align = TextAlign::Left;
    ax.config.title_above = false;

    let mut top_ax = AxesSpec::new(20, ax.cell);
    top_ax.config.title = Some("Fear Me".to_string());
    top_ax.config.ultitle = Some("Inner".to_string());
    top_ax.config.title_bbox = true;
    ax.panels.push(PanelSpec {
        side: Side::Top,
        width_pt: 36.0,
        pad_pt: 4.5,
        axes: Box::new(top_ax),
        share: true,
    });

    let l2 = solve_layout(&fig2).unwrap();
    let host = &l2.axes[0];
    let top_panel = &host.panels[0].axes;
    let abc = host.abc_label.as_ref().unwrap();
    let title = host.title.as_ref().unwrap();
    let panel_title = top_panel.title.as_ref().unwrap();

    // "A." and "Title" must NOT overlap horizontally
    assert_eq!(abc.text, "A.");
    assert!(
        title.x > abc.x + 4.0,
        "title.x={} should be right of abc.x={}",
        title.x,
        abc.x
    );
    // Host title deflected BELOW top panel, ABOVE host plot_box
    assert!(title.y < host.plot_box.y);
    assert!(title.y > top_panel.plot_box.bottom());
    // Top panel's own title sits cleanly ABOVE top panel, and ultitle "Inner" is emitted
    assert!(panel_title.y < top_panel.plot_box.y);
    assert_eq!(top_panel.extra_titles.len(), 1);
    assert_eq!(top_panel.extra_titles[0].text, "Inner");

    // 3. With title_above = true (default), host title sits cleanly ABOVE top panel's own title
    fig2.axes[0].config.title_above = true;
    let l3 = solve_layout(&fig2).unwrap();
    let host3 = &l3.axes[0];
    let top_panel3 = &host3.panels[0].axes;
    let title3 = host3.title.as_ref().unwrap();
    let panel_title3 = top_panel3.title.as_ref().unwrap();
    assert!(title3.y + 0.5 * title3.font_size < panel_title3.y - 0.5 * panel_title3.font_size);
}

#[test]
fn multi_row_outward_frac_spines_use_max_not_sum_across_rows() {
    let make_fig = |nrows: usize| {
        let mut fig = FigureSpec::subplots(nrows, 1);
        fig.size_in = Some((4.0, 2.0 * nrows as f64));
        for ax in &mut fig.axes {
            ax.config.spine_offsets.push(plotato_core::SpineOffset {
                side: Side::Left,
                axes_frac: Some(-0.2),
                outward_pt: None,
            });
            ax.config.yticks = Some(vec![0.0, 5.0, 10.0]);
            ax.series
                .push(line_series(vec![0.0, 100.0], vec![0.0, 10.0], None));
        }
        fig
    };
    let l1 = solve_layout(&make_fig(1)).unwrap();
    let l4 = solve_layout(&make_fig(4)).unwrap();
    // Adding rows with identical outward spine fractions must keep column width & tick count identical
    assert!(
        (l4.axes[0].plot_box.width - l1.axes[0].plot_box.width).abs() < 1e-6,
        "1-row w={}, 4-row w={}",
        l1.axes[0].plot_box.width,
        l4.axes[0].plot_box.width
    );
    assert_eq!(
        l4.axes[3].x_ticks.major.len(),
        l1.axes[0].x_ticks.major.len()
    );
}

#[test]
fn geo_and_taylor_extra_pad_clears_outer_colorbar_guides() {
    // Geo axes with meridian/parallel labels enabled + right colorbar
    let mut fig_geo = FigureSpec::subplots(1, 1);
    fig_geo.axes[0].projection = AxesProjection::Geo {
        projection: plotato_core::GeoProjection::Robinson,
        show_coastlines: true,
        show_graticules: true,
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
        show_labels: true,
        show_lon_labels: None,
        show_lat_labels: None,
        dms: false,
        show_lakes: false,
        round_boundary: true,
        show_minor_graticules: None,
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
    fig_geo.add_colorbar(
        GuideTarget::Axes(0),
        Side::Right,
        "Fire",
        0.0,
        1.0,
        Some("K"),
    );
    let l_geo = solve_layout(&fig_geo).unwrap();
    let geo_pb = l_geo.axes[0].plot_box;
    let geo_cb = &l_geo.colorbars[0];
    // Right colorbar must clear the 22 pt Geo latitude label gutter
    assert!(
        geo_cb.bar_rect.x >= geo_pb.right() + 22.0,
        "geo colorbar x={} overlapped label gutter right of {}",
        geo_cb.bar_rect.x,
        geo_pb.right() + 22.0
    );

    // Taylor axes with correlation label + right colorbar
    let mut fig_taylor = FigureSpec::subplots(1, 1);
    fig_taylor.axes[0].projection = AxesProjection::Taylor {
        quadrant: 1,
        ref_std: Some(1.0),
        std_max: Some(1.5),
        show_rmsd: true,
        corr_ticks: Vec::new(),
        theta_unit: None,
        corr_label: Some("Correlation".to_string()),
    };
    fig_taylor.add_colorbar(
        GuideTarget::Axes(0),
        Side::Right,
        "Fire",
        0.0,
        1.0,
        Some("Bias"),
    );
    let l_taylor = solve_layout(&fig_taylor).unwrap();
    let t_pb = l_taylor.axes[0].plot_box;
    let t_cb = &l_taylor.colorbars[0];
    // Right colorbar must clear the 16 pt Taylor correlation label gutter
    assert!(
        t_cb.bar_rect.x >= t_pb.right() + 16.0,
        "taylor colorbar x={} overlapped label gutter right of {}",
        t_cb.bar_rect.x,
        t_pb.right() + 16.0
    );
}

#[test]
fn fixed_size_uncongested_preserves_exact_margins_and_ratios() {
    let mut fig = FigureSpec::subplots(2, 2);
    fig.size_in = Some((9.0, 6.0));
    fig.suptitle = Some("Uncongested Fixed Size".to_string());
    fig.grid.width_ratios = vec![2.0, 1.0];
    fig.grid.height_ratios = vec![1.0, 1.5];
    fig.grid.outer_pad_pt = 12.0;
    fig.grid.inner_pad_pt = 14.0;
    for (idx, ax) in fig.axes.iter_mut().enumerate() {
        ax.config.title = Some(format!("Panel {idx}"));
        ax.config.xlabel = Some("Time (s)".to_string());
        ax.config.ylabel = Some("Signal".to_string());
        ax.series
            .push(line_series(vec![0.0, 10.0], vec![0.0, 5.0], None));
    }
    fig.add_colorbar(
        GuideTarget::Figure,
        Side::Right,
        "Viridis",
        0.0,
        1.0,
        Some("Intensity"),
    );
    fig.guides.push(make_outer_legend(
        GuideTarget::Figure,
        LegendLocation::OuterBottom,
        &["Series A", "Series B"],
    ));

    let layout = solve_layout(&fig).unwrap();
    assert!((layout.figure_width_pt - 648.0).abs() < 1e-9);
    assert!((layout.figure_height_pt - 432.0).abs() < 1e-9);
    assert_layout_strictly_inside_canvas(&layout);

    // Exact width/height ratios preserved on fast path
    assert!((layout.axes[0].plot_box.width / layout.axes[1].plot_box.width - 2.0).abs() < 1e-6);
    assert!((layout.axes[2].plot_box.height / layout.axes[0].plot_box.height - 1.5).abs() < 1e-6);

    // Outer margins and inter-column padding remain uncompressed (>= 12pt outer, >= 14pt inner)
    assert!(layout.axes[0].plot_box.x > 12.0);
    let col_gap = layout.axes[1].plot_box.x - layout.axes[0].plot_box.right();
    assert!(
        col_gap >= 14.0,
        "expected uncompressed col_gap >= 14, got {col_gap}"
    );
    for i in 0..layout.axes.len() {
        for j in (i + 1)..layout.axes.len() {
            assert!(!rects_overlap(
                layout.axes[i].outer_box,
                layout.axes[j].outer_box
            ));
        }
    }
    assert!(!rects_overlap(
        layout.colorbars[0].bar_rect,
        layout.legends[0].box_rect
    ));
}

#[test]
fn fixed_size_stage1_shrinks_whitespace_before_chrome() {
    // Construct a 1x2 figure with large whitespace padding where shrinking pads alone suffices
    let mut fig_base = FigureSpec::subplots(1, 2);
    fig_base.size_in = Some((3.0, 2.5));
    fig_base.grid.outer_pad_pt = 40.0;
    fig_base.grid.wspace_pt = Some(60.0);
    for ax in &mut fig_base.axes {
        ax.config.ylabel = Some("Y".to_string());
        ax.series
            .push(line_series(vec![0.0, 10.0], vec![0.0, 10.0], None));
    }

    let layout = solve_layout(&fig_base).unwrap();
    assert!((layout.figure_width_pt - 216.0).abs() < 1e-9);
    assert!((layout.figure_height_pt - 180.0).abs() < 1e-9);
    assert_layout_strictly_inside_canvas(&layout);

    // Both columns should still have >= 10pt readable width
    for ax in &layout.axes {
        assert!(
            ax.plot_box.width >= 10.0 - 1e-6,
            "expected width >= 10pt, got {}",
            ax.plot_box.width
        );
    }
    assert!(layout.axes[0].plot_box.right() <= layout.axes[1].plot_box.x + 1e-9);
}

#[test]
fn fixed_size_tight_3x3_with_guides_and_labels_no_overflow() {
    let mut fig = FigureSpec::subplots(3, 3);
    fig.size_in = Some((2.5, 2.5)); // 180pt x 180pt — heavily congested for 3x3 + guides
    fig.suptitle = Some("Tight 3x3 Multi-Subplot Grid".to_string());
    fig.grid.left_labels = vec!["R0".into(), "R1".into(), "R2".into()];
    fig.grid.right_labels = vec!["E0".into(), "E1".into(), "E2".into()];
    fig.grid.top_labels = vec!["C0".into(), "C1".into(), "C2".into()];
    fig.grid.bottom_labels = vec!["B0".into(), "B1".into(), "B2".into()];

    for (i, ax) in fig.axes.iter_mut().enumerate() {
        ax.config.title = Some(format!("Ax {i}"));
        ax.config.xlabel = Some("X Value".to_string());
        ax.config.ylabel = Some("Y Value".to_string());
        ax.series
            .push(line_series(vec![0.0, 100.0], vec![-10.0, 10.0], None));
    }

    // Figure-level outer colorbars and legends plus a per-axes outer colorbar
    fig.add_colorbar(
        GuideTarget::Figure,
        Side::Right,
        "Viridis",
        0.0,
        1.0,
        Some("Flux"),
    );
    fig.add_colorbar(
        GuideTarget::Axes(0),
        Side::Left,
        "Fire",
        -1.0,
        1.0,
        Some("Bias"),
    );
    fig.guides.push(make_outer_legend(
        GuideTarget::Figure,
        LegendLocation::OuterBottom,
        &["Run 1", "Run 2", "Run 3"],
    ));
    fig.guides.push(make_outer_legend(
        GuideTarget::Figure,
        LegendLocation::OuterTop,
        &["Obs"],
    ));

    let layout = solve_layout(&fig).unwrap();
    assert!((layout.figure_width_pt - 180.0).abs() < 1e-9);
    assert!((layout.figure_height_pt - 180.0).abs() < 1e-9);
    assert_eq!(layout.axes.len(), 9);
    assert_eq!(layout.colorbars.len(), 2);
    assert_eq!(layout.legends.len(), 2);

    assert_layout_strictly_inside_canvas(&layout);

    // Plot boxes must be strictly ordered in X across columns and Y across rows (zero overlap)
    for r in 0..3 {
        for c in 0..2 {
            let left_ax = &layout.axes[r * 3 + c];
            let right_ax = &layout.axes[r * 3 + c + 1];
            assert!(
                left_ax.plot_box.right() <= right_ax.plot_box.x + 1e-9,
                "row {r} col {c} overlaps col {}: {:?} vs {:?}",
                c + 1,
                left_ax.plot_box,
                right_ax.plot_box
            );
        }
    }
    for c in 0..3 {
        for r in 0..2 {
            let top_ax = &layout.axes[r * 3 + c];
            let bot_ax = &layout.axes[(r + 1) * 3 + c];
            assert!(
                top_ax.plot_box.bottom() <= bot_ax.plot_box.y + 1e-9,
                "col {c} row {r} overlaps row {}: {:?} vs {:?}",
                r + 1,
                top_ax.plot_box,
                bot_ax.plot_box
            );
        }
    }

    // Minimum cell budget of 10pt per column/row should be achieved (3 * 10 = 30 <= 0.5 * 180)
    for ax in &layout.axes {
        assert!(
            ax.plot_box.width >= 10.0 - 1e-6,
            "expected width >= 10pt, got {}",
            ax.plot_box.width
        );
        assert!(
            ax.plot_box.height >= 10.0 - 1e-6,
            "expected height >= 10pt, got {}",
            ax.plot_box.height
        );
    }
}

#[test]
fn fixed_size_independent_x_and_y_compression() {
    // 1x4 wide-congested, tall-uncongested: X compresses, Y stays uncompressed
    let mut fig = FigureSpec::subplots(1, 4);
    fig.size_in = Some((1.5, 6.0)); // 108pt x 432pt
    fig.suptitle = Some("Independent Axes".to_string());
    for (i, ax) in fig.axes.iter_mut().enumerate() {
        ax.config.title = Some(format!("Col {i}"));
        ax.config.xlabel = Some("X".to_string());
        ax.config.ylabel = Some("Y".to_string());
        ax.series
            .push(line_series(vec![0.0, 10.0], vec![0.0, 10.0], None));
    }
    fig.add_colorbar(
        GuideTarget::Figure,
        Side::Right,
        "Viridis",
        0.0,
        1.0,
        Some("Z"),
    );

    let layout = solve_layout(&fig).unwrap();
    assert_layout_strictly_inside_canvas(&layout);

    // Y is uncongested so plot_box.height should be generous (> 300pt out of 432pt)
    for ax in &layout.axes {
        assert!(
            ax.plot_box.height > 300.0,
            "expected uncompressed height > 300pt, got {}",
            ax.plot_box.height
        );
        assert!(
            ax.plot_box.width >= 10.0 - 1e-6,
            "expected compressed width >= 10pt, got {}",
            ax.plot_box.width
        );
    }
}

#[test]
fn fixed_size_extreme_tiny_canvas_finite_and_non_overflowing() {
    for &(nrows, ncols) in &[(1usize, 1usize), (3, 3)] {
        let mut fig = FigureSpec::subplots(nrows, ncols);
        fig.size_in = Some((0.5, 0.5)); // 36pt x 36pt
        fig.suptitle = Some("Tiny".to_string());
        fig.grid.left_labels = (0..nrows).map(|r| format!("L{r}")).collect();
        fig.grid.top_labels = (0..ncols).map(|c| format!("T{c}")).collect();
        for (i, ax) in fig.axes.iter_mut().enumerate() {
            ax.config.title = Some(format!("t{i}"));
            ax.config.xlabel = Some("x".to_string());
            ax.config.ylabel = Some("y".to_string());
            ax.series
                .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
        }
        fig.add_colorbar(
            GuideTarget::Figure,
            Side::Right,
            "Viridis",
            0.0,
            1.0,
            Some("R"),
        );
        fig.add_colorbar(
            GuideTarget::Figure,
            Side::Bottom,
            "Fire",
            0.0,
            1.0,
            Some("B"),
        );
        fig.guides.push(make_outer_legend(
            GuideTarget::Figure,
            LegendLocation::OuterLeft,
            &["Long Legend Label A", "Long Legend Label B"],
        ));
        fig.guides.push(make_outer_legend(
            GuideTarget::Figure,
            LegendLocation::OuterTop,
            &["Top Entry"],
        ));

        let layout = solve_layout(&fig).unwrap();
        assert!((layout.figure_width_pt - 36.0).abs() < 1e-9);
        assert!((layout.figure_height_pt - 36.0).abs() < 1e-9);
        assert_layout_strictly_inside_canvas(&layout);
    }
}

#[test]
fn wcs_primary_ticklabel_position_and_explicit_tick_values() {
    use plotato_geo::{WcsProjection, WcsSpec, WcsTickFormat, compute_wcs_grid};

    // Slightly rotated TAN WCS so top != bottom and right != left spine intersections
    let angle = 15.0_f64.to_radians();
    let scale = 0.02;
    let base_wcs = WcsSpec {
        projection: WcsProjection::Tan,
        crpix: [50.5, 50.5],
        crval: [180.0, 0.0],
        cd: [
            [-scale * angle.cos(), scale * angle.sin()],
            [scale * angle.sin(), scale * angle.cos()],
        ],
        ..WcsSpec::default()
    };

    let make_wcs_fig = |wcs: WcsSpec| -> FigureSpec {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = AxesProjection::Wcs(wcs);
        fig.axes[0].config.xlim = Some((0.0, 100.0));
        fig.axes[0].config.ylim = Some((0.0, 100.0));
        fig
    };

    let expected_grid = compute_wcs_grid(&base_wcs, (0.0, 100.0), (0.0, 100.0), false, false, 5);
    assert!(!expected_grid.top_ticks.is_empty());
    assert!(!expected_grid.bottom_ticks.is_empty());
    assert!(!expected_grid.left_ticks.is_empty());
    assert!(!expected_grid.right_ticks.is_empty());

    // 1. Top + Right primary ticklabel positions
    let mut wcs_tr = base_wcs.clone();
    wcs_tr.ticklabel_position_lon = Some("t".to_string());
    wcs_tr.ticklabel_position_lat = Some("r".to_string());
    let l_tr = solve_layout(&make_wcs_fig(wcs_tr)).unwrap();
    let al_tr = &l_tr.axes[0];
    assert_eq!(al_tr.x_tick_loc, Some(Side::Top));
    assert_eq!(al_tr.y_tick_loc, Some(Side::Right));
    assert!(al_tr.show_x_ticklabels);
    assert!(al_tr.show_y_ticklabels);
    let tr_x_vals: Vec<f64> = al_tr.x_ticks.major.iter().map(|t| t.value).collect();
    let exp_top_vals: Vec<f64> = expected_grid
        .top_ticks
        .iter()
        .map(|t| t.pixel_pos)
        .collect();
    assert_eq!(tr_x_vals, exp_top_vals);
    let tr_y_vals: Vec<f64> = al_tr.y_ticks.major.iter().map(|t| t.value).collect();
    let exp_right_vals: Vec<f64> = expected_grid
        .right_ticks
        .iter()
        .map(|t| t.pixel_pos)
        .collect();
    assert_eq!(tr_y_vals, exp_right_vals);

    // 2. Both ("bt" / "lr"): primary on bottom/left + top/right secondary axes
    let mut wcs_both = base_wcs.clone();
    wcs_both.ticklabel_position_lon = Some("bt".to_string());
    wcs_both.ticklabel_position_lat = Some("lr".to_string());
    let l_both = solve_layout(&make_wcs_fig(wcs_both)).unwrap();
    let al_both = &l_both.axes[0];
    assert_eq!(al_both.x_tick_loc, Some(Side::Bottom));
    assert_eq!(al_both.y_tick_loc, Some(Side::Left));
    assert!(al_both.show_x_ticklabels);
    assert!(al_both.show_y_ticklabels);
    let both_x_vals: Vec<f64> = al_both.x_ticks.major.iter().map(|t| t.value).collect();
    let exp_bot_vals: Vec<f64> = expected_grid
        .bottom_ticks
        .iter()
        .map(|t| t.pixel_pos)
        .collect();
    assert_eq!(both_x_vals, exp_bot_vals);
    assert!(
        al_both
            .secondary_axes
            .iter()
            .any(|s| s.side == Side::Top && s.ticks.len() == expected_grid.top_ticks.len()),
        "bt must synthesize top secondary ticks"
    );
    assert!(
        al_both
            .secondary_axes
            .iter()
            .any(|s| s.side == Side::Right && s.ticks.len() == expected_grid.right_ticks.len()),
        "lr must synthesize right secondary ticks"
    );

    // 3. Empty string hides tick labels
    let mut wcs_hidden = base_wcs.clone();
    wcs_hidden.ticklabel_position_lon = Some(String::new());
    wcs_hidden.ticklabel_position_lat = Some(String::new());
    let l_hidden = solve_layout(&make_wcs_fig(wcs_hidden)).unwrap();
    assert!(!l_hidden.axes[0].show_x_ticklabels);
    assert!(!l_hidden.axes[0].show_y_ticklabels);

    // 4. Explicit tick_values_lon_deg / tick_values_lat_deg flow through solve() into AxesLayout
    let wcs_explicit = WcsSpec {
        projection: WcsProjection::Tan,
        crpix: [50.5, 50.5],
        crval: [180.0, 0.0],
        cd: [[-0.02, 0.0], [0.0, 0.02]],
        formatter_lon: WcsTickFormat::DecimalDeg,
        formatter_lat: WcsTickFormat::DecimalDeg,
        tick_values_lon_deg: Some(vec![179.5, 180.0, 180.5]),
        tick_values_lat_deg: Some(vec![-0.5, 0.0, 0.5]),
        ..WcsSpec::default()
    };
    let l_exp = solve_layout(&make_wcs_fig(wcs_explicit)).unwrap();
    let al_exp = &l_exp.axes[0];
    assert_eq!(
        al_exp.x_ticks.major.len(),
        3,
        "expected 3 explicit lon ticks, got {:?}",
        al_exp.x_ticks.major
    );
    assert_eq!(
        al_exp.y_ticks.major.len(),
        3,
        "expected 3 explicit lat ticks, got {:?}",
        al_exp.y_ticks.major
    );
    let x_labels: Vec<&str> = al_exp
        .x_ticks
        .major
        .iter()
        .map(|t| t.label.as_str())
        .collect();
    assert!(
        x_labels.iter().any(|l| l.contains("180")),
        "expected 180° label in {x_labels:?}"
    );
}

#[test]
fn inbounds_1d_clips_line_and_scatter_and_falls_back_when_empty() {
    // 1. Line series: inbounds=true clips Y tightly to visible X slice
    let mut fig_line = FigureSpec::subplots(1, 1);
    fig_line.axes[0].series.push(line_series(
        vec![0.0, 2.0, 3.0, 4.0, 10.0],
        vec![-250.0, 10.0, 15.0, 20.0, 400.0],
        None,
    ));
    fig_line.axes[0].config.xlim = Some((2.0, 4.0));
    fig_line.axes[0].config.inbounds = false;
    let layout_full = solve_layout(&fig_line).unwrap();
    assert!(layout_full.axes[0].y_bounds.0 < -250.0);
    assert!(layout_full.axes[0].y_bounds.1 > 400.0);

    fig_line.axes[0].config.inbounds = true;
    let layout_in = solve_layout(&fig_line).unwrap();
    // Visible Y is [10.0, 20.0] -> 5% margin => [9.5, 20.5]
    assert!((layout_in.axes[0].y_bounds.0 - 9.5).abs() < 1e-9);
    assert!((layout_in.axes[0].y_bounds.1 - 20.5).abs() < 1e-9);

    // 2. Scatter series: inbounds=true clips Y tightly to visible X slice
    let mut fig_scatter = FigureSpec::subplots(1, 1);
    fig_scatter.axes[0].series.push(SeriesSpec::Scatter {
        x: vec![-10.0, 1.0, 2.0, 3.0, 50.0],
        y: vec![1000.0, 4.0, 6.0, 8.0, -1000.0],
        sizes: vec![12.0],
        color: Color::BLACK,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: MarkerShape::Circle,
        edgecolor: None,
        edgewidth: 0.5,
        alpha: 1.0,
        label: None,
        zorder: 1,
        source_len: None,
        source_indices: None,
    });
    fig_scatter.axes[0].config.xlim = Some((1.0, 3.0));
    fig_scatter.axes[0].config.inbounds = true;
    let layout_sc = solve_layout(&fig_scatter).unwrap();
    // Visible Y is [4.0, 8.0] -> 5% margin => [3.8, 8.2]
    assert!((layout_sc.axes[0].y_bounds.0 - 3.8).abs() < 1e-9);
    assert!((layout_sc.axes[0].y_bounds.1 - 8.2).abs() < 1e-9);

    // 3. Empty X slice falls back safely to full Y bounds
    fig_scatter.axes[0].config.xlim = Some((10.0, 20.0));
    let layout_empty_slice = solve_layout(&fig_scatter).unwrap();
    assert!(layout_empty_slice.axes[0].y_bounds.0 < -1000.0);
    assert!(layout_empty_slice.axes[0].y_bounds.1 > 1000.0);

    // 4. Symmetric: explicit ylim + auto xlim with inbounds=true clips X tightly
    let mut fig_sym = FigureSpec::subplots(1, 1);
    fig_sym.axes[0].series.push(line_series(
        vec![-500.0, 2.0, 6.0, 500.0],
        vec![-100.0, 1.0, 2.0, 100.0],
        None,
    ));
    fig_sym.axes[0].config.ylim = Some((0.0, 5.0));
    fig_sym.axes[0].config.inbounds = true;
    let layout_sym = solve_layout(&fig_sym).unwrap();
    // Visible X is [2.0, 6.0] -> 5% margin => [1.8, 6.2]
    assert!((layout_sym.axes[0].x_bounds.0 - 1.8).abs() < 1e-9);
    assert!((layout_sym.axes[0].x_bounds.1 - 6.2).abs() < 1e-9);
}

#[test]
fn tufte_spine_bounds_clip_ticks_and_preserve_data_limits() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].series.push(line_series(
        vec![0.0, 2.0, 5.0, 8.0, 10.0],
        vec![-10.0, -2.0, 4.0, 8.0, 20.0],
        None,
    ));
    fig.axes[0].config.xlim = Some((0.0, 10.0));
    fig.axes[0].config.ylim = Some((-10.0, 20.0));
    fig.axes[0].config.minor_ticks_x = Some(true);
    fig.axes[0].config.minor_ticks_y = Some(true);

    let unclipped = solve_layout(&fig).unwrap();
    assert_eq!(unclipped.axes[0].x_bounds, (0.0, 10.0));
    assert_eq!(unclipped.axes[0].y_bounds, (-10.0, 20.0));
    assert_eq!(unclipped.axes[0].spine_x_bounds, None);
    assert_eq!(unclipped.axes[0].spine_y_bounds, None);
    assert!(
        unclipped.axes[0]
            .x_ticks
            .major
            .iter()
            .any(|t| t.value < 2.0 || t.value > 8.0)
    );
    assert!(
        unclipped.axes[0]
            .y_ticks
            .major
            .iter()
            .any(|t| t.value < 0.0 || t.value > 10.0)
    );

    // Apply Tufte spine bounds (including reversed order for Y to test normalization)
    fig.axes[0].config.x_bounds = Some((2.0, 8.0));
    fig.axes[0].config.y_bounds = Some((10.0, 0.0));

    let clipped = solve_layout(&fig).unwrap();
    let al = &clipped.axes[0];
    // Full data limits remain completely untouched
    assert_eq!(al.x_bounds, (0.0, 10.0));
    assert_eq!(al.y_bounds, (-10.0, 20.0));
    // Spine bounds propagate to AxesLayout
    assert_eq!(al.spine_x_bounds, Some((2.0, 8.0)));
    assert_eq!(al.spine_y_bounds, Some((10.0, 0.0)));
    // Major and minor ticks are strictly filtered to spine bounds
    assert!(!al.x_ticks.major.is_empty());
    assert!(
        al.x_ticks
            .major
            .iter()
            .all(|t| t.value >= 2.0 - 1e-9 && t.value <= 8.0 + 1e-9)
    );
    assert!(
        al.x_ticks
            .minor
            .iter()
            .all(|v| ((2.0 - 1e-9)..=(8.0 + 1e-9)).contains(v))
    );
    assert!(!al.y_ticks.major.is_empty());
    assert!(
        al.y_ticks
            .major
            .iter()
            .all(|t| t.value >= 0.0 - 1e-9 && t.value <= 10.0 + 1e-9)
    );
    assert!(
        al.y_ticks
            .minor
            .iter()
            .all(|v| ((0.0 - 1e-9)..=(10.0 + 1e-9)).contains(v))
    );
}

#[test]
fn inset_target_right_colorbar_aligns_to_inset_plot_box() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((6.0, 5.0));

    let host_cell = fig.axes[0].cell;
    let inset_id = 42;
    let mut inset_ax = AxesSpec::new(inset_id, host_cell);
    inset_ax.series.push(SeriesSpec::Image {
        data: vec![0.0, 1.0, 2.0, 3.0],
        nrows: 2,
        ncols: 2,
        extent: None,
        colormap: "Viridis".to_string(),
        vmin: Some(0.0),
        vmax: Some(3.0),
        origin_lower: false,
        interpolation: Interpolation::Nearest,
        alpha: 1.0,
        label: None,
        zorder: 1,
    });

    // Lower 70% of host (mimicking a clustermap heatmap beneath a column dendrogram)
    fig.axes[0].insets.push(InsetSpec {
        bounds_frac: [0.2, 0.0, 0.8, 0.7],
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: false,
        indicator_color: Color::BLACK,
        indicator_linewidth: None,
        indicator_facecolor: None,
        indicator_dashed: false,
        axes: Box::new(inset_ax),
    });

    fig.add_colorbar(
        GuideTarget::Axes(inset_id),
        Side::Right,
        "Viridis",
        0.0,
        3.0,
        Some("Expression"),
    );

    let layout = solve_layout(&fig).unwrap();
    let host = &layout.axes[0];
    assert_eq!(host.insets.len(), 1);
    let inset_box = host.insets[0].axes.plot_box;

    assert_eq!(layout.colorbars.len(), 1);
    let cb = &layout.colorbars[0];
    assert!(!cb.horizontal);

    // Colorbar must align with the inset's vertical span (lower 70%), not the host's full height
    assert!(
        (cb.bar_rect.y - inset_box.y).abs() <= 1.0,
        "colorbar y ({}) should match inset plot_box.y ({}) within 1pt (host y = {})",
        cb.bar_rect.y,
        inset_box.y,
        host.plot_box.y
    );
    assert!(
        (cb.bar_rect.height - inset_box.height).abs() <= 1.0,
        "colorbar height ({}) should match inset plot_box.height ({}) within 1pt (host height = {})",
        cb.bar_rect.height,
        inset_box.height,
        host.plot_box.height
    );
    assert!(
        (cb.bar_rect.height - host.plot_box.height).abs() > 20.0,
        "colorbar height ({}) unexpectedly matched host height ({})",
        cb.bar_rect.height,
        host.plot_box.height
    );
}

#[test]
fn legend_layout_resolves_label_title_and_item_text_colors() {
    let pink = Color::from_hex("#ff00aa").unwrap();
    let teal = Color::from_hex("#00aabb").unwrap();
    let gold = Color::from_hex("#ddaa00").unwrap();
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], Some("zeta")));
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![1.0, 0.0], Some("alpha")));
    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::UpperRight,
        None,
        Some("Title"),
    );

    let lay = solve_layout(&fig).unwrap();
    let leg = &lay.legends[0];
    assert_eq!(leg.label_color, None);
    assert_eq!(leg.title.as_ref().unwrap().color, fig.theme.label_color);
    assert!(leg.items.iter().all(|it| it.text_color.is_none()));

    if let Some(GuideSpec::Legend {
        entries,
        label_color,
        alphabetize,
        ..
    }) = fig.guides.last_mut()
    {
        *label_color = Some(pink);
        *alphabetize = true;
        entries[0].text_color = Some(teal); // "zeta" (displayed second)
    }
    let lay = solve_layout(&fig).unwrap();
    let leg = &lay.legends[0];
    assert_eq!(leg.label_color, Some(pink));
    assert_eq!(leg.title.as_ref().unwrap().color, pink);
    let labels: Vec<&str> = leg.items.iter().map(|it| it.entry.label.as_str()).collect();
    assert_eq!(labels, ["alpha", "zeta"]);
    assert_eq!(leg.items[0].text_color, Some(pink));
    assert_eq!(leg.items[1].text_color, Some(teal));
    assert_eq!(leg.item_text_color(&leg.items[1], &fig.theme), teal);

    if let Some(GuideSpec::Legend { title_color, .. }) = fig.guides.last_mut() {
        *title_color = Some(gold);
    }
    let lay = solve_layout(&fig).unwrap();
    assert_eq!(lay.legends[0].title.as_ref().unwrap().color, gold);
    assert_eq!(lay.legends[0].title_color, Some(gold));

    // ThemeOverride.label_color flows into the default legend ink.
    let mut fig2 = FigureSpec::subplots(1, 1);
    fig2.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], Some("A")));
    fig2.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::UpperRight,
        None,
        Some("T"),
    );
    fig2.theme_override = Some(plotato_core::ThemeOverride {
        label_color: Some(pink),
        ..Default::default()
    });
    let lay2 = solve_layout(&fig2).unwrap();
    assert_eq!(lay2.legends[0].title.as_ref().unwrap().color, pink);
    assert_eq!(
        lay2.legends[0].item_text_color(&lay2.legends[0].items[0], &lay2.theme),
        pink
    );
}
