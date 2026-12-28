use super::*;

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
