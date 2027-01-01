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
