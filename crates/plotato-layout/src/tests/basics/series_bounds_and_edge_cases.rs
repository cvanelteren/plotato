use super::*;

#[test]
fn bounds_all_16_series_variants_and_scales() {
    // 1. Line + Scatter + NaN/Inf filtering
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].series.push(line_series(
        vec![f64::NAN, 1.0, 5.0, f64::INFINITY],
        vec![f64::NEG_INFINITY, 2.0, 12.0, f64::NAN],
        None,
    ));
    fig.axes[0].series.push(SeriesSpec::Scatter {
        x: vec![0.0],
        y: vec![2.0],
        sizes: vec![10.0],
        color: Color::rgb(0.8, 0.2, 0.2),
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
    let l = solve_layout(&fig).unwrap();
    // raw x=[0,5], y=[2,12] -> 5% margin: x=[-0.25, 5.25], y=[1.5, 12.5]
    assert!((l.axes[0].x_bounds.0 - (-0.25)).abs() < 1e-9);
    assert!((l.axes[0].x_bounds.1 - 5.25).abs() < 1e-9);
    assert!((l.axes[0].y_bounds.0 - 1.5).abs() < 1e-9);
    assert!((l.axes[0].y_bounds.1 - 12.5).abs() < 1e-9);

    // 2. Bar positive anchored at 0.0 and negative anchored at 0.0
    let mut fig_bar = FigureSpec::subplots(1, 2);
    fig_bar.grid.share_y = ShareMode::None;
    fig_bar.axes[0].series.push(SeriesSpec::Bar {
        positions: vec![0.0, 1.0, 2.0],
        heights: vec![4.0, 10.0, 6.0],
        bottoms: None,
        width: 0.8,
        horizontal: false,
        color: Color::rgb(0.2, 0.4, 0.8),
        edgecolor: None,
        edgewidth: 0.6,
        alpha: 1.0,
        label: None,
        category_labels: Some(vec!["A".into(), "B".into(), "C".into()]),
        hatch: HatchPattern::None,
        zorder: 1,
    });
    fig_bar.axes[1].series.push(SeriesSpec::Bar {
        positions: vec![0.0, 1.0],
        heights: vec![-10.0, -4.0],
        bottoms: None,
        width: 0.8,
        horizontal: false,
        color: Color::rgb(0.8, 0.2, 0.2),
        edgecolor: None,
        edgewidth: 0.6,
        alpha: 1.0,
        label: None,
        category_labels: None,
        hatch: HatchPattern::None,
        zorder: 1,
    });
    let lb = solve_layout(&fig_bar).unwrap();
    assert!((lb.axes[0].y_bounds.0 - 0.0).abs() < 1e-9);
    assert!((lb.axes[0].y_bounds.1 - 10.5).abs() < 1e-9);
    assert!((lb.axes[1].y_bounds.0 - (-10.5)).abs() < 1e-9);
    assert!((lb.axes[1].y_bounds.1 - 0.0).abs() < 1e-9);
    assert_eq!(
        lb.axes[0]
            .x_ticks
            .major
            .iter()
            .map(|t| t.label.as_str())
            .collect::<Vec<_>>(),
        vec!["A", "B", "C"]
    );

    // 3. Histogram, BoxPlot, ViolinPlot, FillBetween, ErrorBar, Quiver
    let mut fig_stats = FigureSpec::subplots(2, 3);
    fig_stats.grid.share_x = ShareMode::None;
    fig_stats.grid.share_y = ShareMode::None;
    fig_stats.axes[0].series.push(SeriesSpec::Histogram {
        values: vec![1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
        bins: 3,
        range: Some((1.0, 4.0)),
        density: false,
        cumulative: false,
        horizontal: false,
        color: Color::rgb(0.2, 0.4, 0.8),
        edgecolor: None,
        alpha: 0.8,
        label: None,
        hatch: HatchPattern::None,
        zorder: 1,
    });
    fig_stats.axes[1].series.push(SeriesSpec::BoxPlot {
        groups: vec![BoxGroupData {
            label: None,
            values: vec![2.0, 4.0, 6.0, 8.0, 10.0],
        }],
        positions: vec![1.0],
        width: 0.5,
        horizontal: false,
        show_fliers: true,
        show_means: false,
        color: Color::rgb(0.2, 0.4, 0.8),
        edgecolor: Color::BLACK,
        alpha: 0.8,
        label: None,
        hatch: HatchPattern::None,
        zorder: 1,
    });
    fig_stats.axes[2].series.push(SeriesSpec::ViolinPlot {
        groups: vec![ViolinGroupData {
            label: None,
            values: vec![-2.0, 0.0, 2.0, 4.0],
        }],
        positions: vec![0.0],
        width: 0.6,
        horizontal: true,
        side: plotato_core::ViolinSide::Both,
        show_box: true,
        show_median: true,
        color: Color::rgb(0.2, 0.7, 0.3),
        edgecolor: Color::BLACK,
        alpha: 0.8,
        label: None,
        zorder: 1,
    });
    fig_stats.axes[3].series.push(SeriesSpec::FillBetween {
        x: vec![0.0, 10.0],
        y1: vec![1.0, 2.0],
        y2: vec![5.0, 8.0],
        color: Color::rgb(0.2, 0.4, 0.8),
        alpha: 0.3,
        edgecolor: None,
        edgewidth: 0.0,
        label: None,
        hatch: HatchPattern::None,
        zorder: 1,
    });
    fig_stats.axes[4].series.push(SeriesSpec::ErrorBar {
        x: vec![2.0, 8.0],
        y: vec![10.0, 20.0],
        xerr: Some(vec![0.5, 1.0]),
        yerr: Some(vec![2.0, 3.0]),
        color: Color::BLACK,
        linewidth: 1.0,
        capsize: 3.0,
        xerr_low: None,
        yerr_low: None,
        ecolor: None,
        elinewidth: None,
        capthick: None,
        marker: MarkerShape::Circle,
        markersize: 4.0,
        alpha: 1.0,
        label: None,
        zorder: 1,
    });
    fig_stats.axes[5].series.push(SeriesSpec::Quiver {
        x: vec![0.0, 10.0],
        y: vec![0.0, 10.0],
        u: vec![1.0, -1.0],
        v: vec![2.0, 2.0],
        color: Color::BLACK,
        scale: None,
        linewidth: 1.0,
        head_length: 4.0,
        head_width: 3.0,
        alpha: 1.0,
        label: None,
        zorder: 1,
    });
    let ls = solve_layout(&fig_stats).unwrap();
    assert_eq!(ls.axes[0].y_bounds.0, 0.0);
    assert!(ls.axes[0].y_bounds.1 > 0.0);
    assert!(ls.axes[1].x_bounds.0 < 0.75 && ls.axes[1].x_bounds.1 > 1.25);
    assert!(ls.axes[2].x_bounds.0 < -2.0 && ls.axes[2].x_bounds.1 > 4.0);
    assert!(ls.axes[3].y_bounds.0 < 1.0 && ls.axes[3].y_bounds.1 > 8.0);
    assert!(ls.axes[4].x_bounds.0 < 1.5 && ls.axes[4].x_bounds.1 > 9.0);
    assert!(ls.axes[4].y_bounds.0 < 8.0 && ls.axes[4].y_bounds.1 > 23.0);
    assert!((ls.axes[5].x_bounds.0 - (-0.5)).abs() < 1e-9);

    // 4. Image (no extent), QuadMesh, Contour (0% tight margins) & explicit margin override
    let mut fig_grid = FigureSpec::subplots(2, 2);
    fig_grid.grid.share_x = ShareMode::None;
    fig_grid.grid.share_y = ShareMode::None;
    fig_grid.axes[0].series.push(SeriesSpec::Image {
        data: vec![0.0; 12],
        nrows: 3,
        ncols: 4,
        extent: None,
        colormap: "Fire".into(),
        vmin: None,
        vmax: None,
        origin_lower: true,
        interpolation: Interpolation::Nearest,
        alpha: 1.0,
        label: None,
        zorder: 0,
    });
    fig_grid.axes[1].series.push(SeriesSpec::QuadMesh {
        x_edges: vec![0.0, 1.0, 2.0],
        y_edges: vec![10.0, 20.0],
        z: vec![1.0, 2.0],
        nrows: 1,
        ncols: 2,
        colormap: "Viridis".into(),
        vmin: None,
        vmax: None,
        alpha: 1.0,
        edgecolor: None,
        linewidth: None,
        label: None,
        zorder: 0,
    });
    fig_grid.axes[2].series.push(SeriesSpec::Contour {
        x: vec![-5.0, 5.0],
        y: vec![-2.0, 2.0],
        z: vec![0.0, 1.0, 1.0, 0.0],
        nrows: 2,
        ncols: 2,
        levels: vec![0.5],
        filled: true,
        extend: plotato_core::ColorbarExtend::Neither,
        colormap: "BuRd".into(),
        vmin: None,
        vmax: None,
        linewidth: 1.0,
        linewidths: None,
        linestyles: None,
        alpha: 1.0,
        label: None,
        zorder: 0,
    });
    fig_grid.axes[3].config.margin_x = Some(0.10);
    fig_grid.axes[3].series.push(SeriesSpec::Contour {
        x: vec![0.0, 10.0],
        y: vec![0.0, 10.0],
        z: vec![0.0; 4],
        nrows: 2,
        ncols: 2,
        levels: vec![0.5],
        filled: false,
        extend: plotato_core::ColorbarExtend::Neither,
        colormap: "BuRd".into(),
        vmin: None,
        vmax: None,
        linewidth: 1.0,
        linewidths: None,
        linestyles: None,
        alpha: 1.0,
        label: None,
        zorder: 0,
    });
    let lg = solve_layout(&fig_grid).unwrap();
    assert_eq!(lg.axes[0].x_bounds, (-0.5, 3.5));
    assert_eq!(lg.axes[0].y_bounds, (-0.5, 2.5));
    assert_eq!(lg.axes[1].x_bounds, (0.0, 2.0));
    assert_eq!(lg.axes[1].y_bounds, (10.0, 20.0));
    assert_eq!(lg.axes[2].x_bounds, (-5.0, 5.0));
    assert_eq!(lg.axes[2].y_bounds, (-2.0, 2.0));
    assert!((lg.axes[3].x_bounds.0 - (-1.0)).abs() < 1e-9);
    assert!((lg.axes[3].x_bounds.1 - 11.0).abs() < 1e-9);

    // 5. All 4 3D variants
    let mut fig_3d = FigureSpec::subplots(2, 2);
    fig_3d.grid.share_x = ShareMode::None;
    fig_3d.grid.share_y = ShareMode::None;
    for ax in &mut fig_3d.axes {
        ax.projection = AxesProjection::ThreeD(Camera3D::default());
    }
    fig_3d.axes[0].series.push(SeriesSpec::Surface3D {
        x: vec![0.0, 10.0],
        y: vec![0.0, 10.0],
        z: vec![-1.0, 1.0],
        nrows: 2,
        ncols: 2,
        colormap: "Viridis".into(),
        vmin: None,
        vmax: None,
        wireframe: false,
        alpha: 1.0,
        label: None,
        vertex_colors: None,
    });
    fig_3d.axes[1].series.push(SeriesSpec::Scatter3D {
        x: vec![1.0, 2.0],
        y: vec![3.0, 4.0],
        z: vec![5.0, 6.0],
        sizes: vec![4.0, 4.0],
        color: Color::rgb(0.8, 0.2, 0.2),
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        alpha: 1.0,
        label: None,
    });
    fig_3d.axes[2].series.push(SeriesSpec::Line3D {
        x: vec![0.0, 1.0],
        y: vec![0.0, 2.0],
        z: vec![0.0, 3.0],
        color: Color::rgb(0.2, 0.4, 0.8),
        linewidth: 1.5,
        alpha: 1.0,
        label: None,
        linestyle: plotato_style::LineStyle::Solid,
        dash_pattern: None,
        dash_offset: None,
    });
    fig_3d.axes[3].series.push(SeriesSpec::Mesh3D {
        vertices: vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 4.0, 8.0]],
        indices: vec![[0, 1, 2]],
        vertex_colors: None,
        face_color: Color::rgb(0.2, 0.7, 0.3),
        alpha: 1.0,
        label: None,
    });
    let l3d = solve_layout(&fig_3d).unwrap();
    for ax in &l3d.axes {
        assert!(ax.z_bounds.is_some());
        assert!(ax.z_ticks.is_some());
    }
    assert!(l3d.axes[3].z_bounds.unwrap().1 > 8.0);

    // 6. Log scale margin in transformed space
    let mut fig_log = FigureSpec::subplots(1, 1);
    fig_log.axes[0].config.yscale = ScaleKind::Log { base: 10.0 };
    fig_log.axes[0]
        .series
        .push(line_series(vec![1.0, 2.0], vec![-5.0, 10.0, 100.0], None));
    let l_log = solve_layout(&fig_log).unwrap();
    assert!((l_log.axes[0].y_bounds.0 - 10.0_f64.powf(0.95)).abs() < 1e-6);
    assert!((l_log.axes[0].y_bounds.1 - 10.0_f64.powf(2.05)).abs() < 1e-6);
}

#[test]
fn empty_and_edge_cases_and_validation() {
    // Empty series defaults to (0, 1)
    let fig_empty_series = FigureSpec::subplots(1, 1);
    let l_empty = solve_layout(&fig_empty_series).unwrap();
    assert_eq!(l_empty.axes[0].x_bounds, (0.0, 1.0));
    assert_eq!(l_empty.axes[0].y_bounds, (0.0, 1.0));

    // Empty axes vec
    let mut fig_no_axes = FigureSpec::subplots(1, 1);
    fig_no_axes.axes.clear();
    let l_no_axes = solve_layout(&fig_no_axes).unwrap();
    assert!(l_no_axes.axes.is_empty());
    assert!(l_no_axes.figure_width_pt > 0.0);

    // All-NaN data falls back to (0, 1)
    let mut fig_nan = FigureSpec::subplots(1, 1);
    fig_nan.axes[0].series.push(line_series(
        vec![f64::NAN, f64::INFINITY],
        vec![f64::NEG_INFINITY],
        None,
    ));
    let l_nan = solve_layout(&fig_nan).unwrap();
    assert_eq!(l_nan.axes[0].x_bounds, (0.0, 1.0));
    assert_eq!(l_nan.axes[0].y_bounds, (0.0, 1.0));

    // Explicit xlim / ylim + custom xticks/xticklabels + title_align
    let mut fig_lim = FigureSpec::subplots(1, 1);
    fig_lim.axes[0].config.xlim = Some((2.0, 8.0));
    fig_lim.axes[0].config.ylim = Some((-1.0, 1.0));
    fig_lim.axes[0].config.xticks = Some(vec![2.0, 5.0, 8.0]);
    fig_lim.axes[0].config.xticklabels = Some(vec!["low".into(), "mid".into(), "high".into()]);
    fig_lim.axes[0].config.title = Some("Aligned".into());
    fig_lim.axes[0].config.title_align = TextAlign::Left;
    fig_lim.axes[0].config.aspect = Some(1.0);
    let l_lim = solve_layout(&fig_lim).unwrap();
    assert_eq!(l_lim.axes[0].x_bounds, (2.0, 8.0));
    assert_eq!(l_lim.axes[0].y_bounds, (-1.0, 1.0));
    assert_eq!(l_lim.axes[0].x_ticks.major.len(), 3);
    assert_eq!(l_lim.axes[0].x_ticks.major[1].label, "mid");
    // aspect = 1.0 with x_span=6, y_span=2 -> box width / height = 3.0
    assert!(((l_lim.axes[0].plot_box.width / l_lim.axes[0].plot_box.height) - 3.0).abs() < 1e-6);

    // Validation errors
    let mut bad_grid = FigureSpec::subplots(1, 1);
    bad_grid.grid.nrows = 0;
    assert!(matches!(
        solve_layout(&bad_grid),
        Err(LayoutError::InvalidGrid(_))
    ));

    let mut bad_cell = FigureSpec::subplots(1, 1);
    bad_cell.axes[0].cell.row = 1;
    assert!(matches!(
        solve_layout(&bad_cell),
        Err(LayoutError::CellOutOfBounds(_))
    ));
}
