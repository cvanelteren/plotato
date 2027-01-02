use super::*;

#[test]
fn polar_axes_square_box_and_radial_bounds() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].projection = AxesProjection::Polar;
    fig.axes[0].series.push(line_series(
        vec![0.0, 1.5, 3.0, 4.5],
        vec![2.0, 8.0, f64::NAN, 10.0],
        Some("r(theta)"),
    ));

    let layout = solve_layout(&fig).unwrap();
    let ax = &layout.axes[0];
    assert!((ax.plot_box.width - ax.plot_box.height).abs() < 1e-6);
    assert!((ax.x_bounds.0 - 0.0).abs() < 1e-9);
    assert!((ax.x_bounds.1 - std::f64::consts::TAU).abs() < 1e-9);
    assert!((ax.y_bounds.0 - 0.0).abs() < 1e-9);
    assert!((ax.y_bounds.1 - 10.5).abs() < 1e-9);
    assert!(!ax.show_x_ticklabels);
    assert!(!ax.show_y_ticklabels);
}

#[test]
fn geo_and_globe3d_aspect_and_bounds() {
    let mut fig = FigureSpec::subplots(1, 3);
    fig.axes[0].projection = AxesProjection::Geo {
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
        show_labels: false,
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
    fig.axes[1].projection = AxesProjection::Geo {
        projection: plotato_core::GeoProjection::Orthographic {
            center_lon: 0.0,
            center_lat: 20.0,
        },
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
        show_labels: false,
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
    fig.axes[2].projection = AxesProjection::Globe3D {
        camera: Camera3D::default(),
        show_coastlines: true,
        show_graticules: true,
        ocean_color: Color::from_hex("#d8eaf6").unwrap(),
        land_color: Color::from_hex("#d5dec8").unwrap(),
        show_borders: false,
        show_rivers: false,
    };

    let layout = solve_layout(&fig).unwrap();

    // Robinson natural aspect
    let (rxmin, rxmax, rymin, rymax) =
        plotato_geo::projection_bounds(plotato_core::GeoProjection::Robinson);
    let rob_ax = &layout.axes[0];
    assert!((rob_ax.x_bounds.0 - rxmin).abs() < 1e-9);
    assert!((rob_ax.x_bounds.1 - rxmax).abs() < 1e-9);
    assert!((rob_ax.y_bounds.0 - rymin).abs() < 1e-9);
    assert!((rob_ax.y_bounds.1 - rymax).abs() < 1e-9);
    let expected_rob_aspect = (rxmax - rxmin) / (rymax - rymin);
    assert!(((rob_ax.plot_box.width / rob_ax.plot_box.height) - expected_rob_aspect).abs() < 1e-6);
    assert!(!rob_ax.show_x_ticklabels);
    assert!(!rob_ax.show_y_ticklabels);

    // Orthographic is 1:1 circular
    let ortho_ax = &layout.axes[1];
    assert!((ortho_ax.plot_box.width - ortho_ax.plot_box.height).abs() < 1e-6);
    assert!(!ortho_ax.show_x_ticklabels);
    assert!(!ortho_ax.show_y_ticklabels);

    // Globe3D is square with [-1, 1]^3 bounds
    let globe_ax = &layout.axes[2];
    assert!((globe_ax.plot_box.width - globe_ax.plot_box.height).abs() < 1e-6);
    assert_eq!(globe_ax.x_bounds, (-1.0, 1.0));
    assert_eq!(globe_ax.y_bounds, (-1.0, 1.0));
    assert_eq!(globe_ax.z_bounds, Some((-1.0, 1.0)));
    assert!(!globe_ax.show_x_ticklabels);
    assert!(!globe_ax.show_y_ticklabels);
}

#[test]
fn twin_x_and_twin_y_non_overlapping_labels_and_title() {
    let mut fig = FigureSpec::subplots(1, 1);
    let ax = &mut fig.axes[0];
    ax.config.title = Some("Dual-Twin Response".to_string());
    ax.config.xlabel = Some("Bottom X".to_string());
    ax.config.ylabel = Some("Left Y".to_string());
    ax.series
        .push(line_series(vec![0.0, 10.0], vec![0.0, 50.0], None));

    let mut tx = AxesSpec::new(100, ax.cell);
    tx.config.ylabel = Some("Right Temperature (K)".to_string());
    tx.series
        .push(line_series(vec![0.0, 10.0], vec![250.0, 350.0], None));
    ax.twin_x = Some(Box::new(tx));

    let mut ty = AxesSpec::new(101, ax.cell);
    ty.config.xlabel = Some("Top Wavelength (nm)".to_string());
    ty.series
        .push(line_series(vec![400.0, 700.0], vec![0.0, 50.0], None));
    ax.twin_y = Some(Box::new(ty));

    let layout = solve_layout(&fig).unwrap();
    let ax_l = &layout.axes[0];
    let tx_l = ax_l.twin_x.as_ref().expect("twin_x layout missing");
    let ty_l = ax_l.twin_y.as_ref().expect("twin_y layout missing");

    assert!(tx_l.bounds.0 < 250.0 && tx_l.bounds.1 > 350.0);
    assert!(ty_l.bounds.0 < 400.0 && ty_l.bounds.1 > 700.0);
    assert!(!tx_l.ticks.major.is_empty());
    assert!(!ty_l.ticks.major.is_empty());

    // Right twin label is outside plot_box.right() and inside figure_width_pt
    let tx_lbl = tx_l.label.as_ref().expect("twin_x label missing");
    assert!(tx_lbl.x > ax_l.plot_box.right());
    assert!(tx_lbl.x < layout.figure_width_pt);

    // Top twin label is above plot_box.y, and title is strictly above top twin label
    let ty_lbl = ty_l.label.as_ref().expect("twin_y label missing");
    let title = ax_l.title.as_ref().expect("title missing");
    assert!(ty_lbl.y < ax_l.plot_box.y);
    assert!(
        title.y + 0.5 * title.font_size < ty_lbl.y - 0.5 * ty_lbl.font_size,
        "title (y={}) overlaps twin_y label (y={})",
        title.y,
        ty_lbl.y
    );
}

#[test]
fn marginal_panels_right_and_top_exact_alignment_and_zero_overlap() {
    let mut fig = FigureSpec::subplots(1, 1);
    let ax = &mut fig.axes[0];
    ax.config.title = Some("Joint Distribution".to_string());
    ax.series
        .push(line_series(vec![0.0, 10.0], vec![0.0, 20.0], None));

    let mut right_ax = AxesSpec::new(10, ax.cell);
    right_ax
        .series
        .push(line_series(vec![0.0, 5.0], vec![0.0, 20.0], None));
    ax.panels.push(plotato_core::PanelSpec {
        side: Side::Right,
        width_pt: 36.0,
        pad_pt: 4.4,
        axes: Box::new(right_ax),
        share: true,
    });

    let mut top_ax = AxesSpec::new(11, ax.cell);
    top_ax
        .series
        .push(line_series(vec![0.0, 10.0], vec![0.0, 8.0], None));
    ax.panels.push(plotato_core::PanelSpec {
        side: Side::Top,
        width_pt: 36.0,
        pad_pt: 4.4,
        axes: Box::new(top_ax),
        share: true,
    });

    let layout = solve_layout(&fig).unwrap();
    let canvas = Rect::new(0.0, 0.0, layout.figure_width_pt, layout.figure_height_pt);
    let host = &layout.axes[0];
    assert_eq!(host.panels.len(), 2);

    let right_p = &host.panels[0];
    assert_eq!(right_p.side, Side::Right);
    assert!((right_p.axes.plot_box.y - host.plot_box.y).abs() < 1e-9);
    assert!((right_p.axes.plot_box.height - host.plot_box.height).abs() < 1e-9);
    // Includes panel_pad_em + facing tick-label clearance (>= 4.4pt)
    assert!(right_p.axes.plot_box.x >= host.plot_box.right() + 9.0);
    assert!((right_p.axes.plot_box.width - 36.0).abs() < 1e-9);
    assert!(!rects_overlap(host.plot_box, right_p.axes.plot_box));
    assert!(rect_contains(canvas, right_p.axes.plot_box));

    let top_p = &host.panels[1];
    assert_eq!(top_p.side, Side::Top);
    assert!((top_p.axes.plot_box.x - host.plot_box.x).abs() < 1e-9);
    assert!((top_p.axes.plot_box.width - host.plot_box.width).abs() < 1e-9);
    // Includes panel_pad_em + facing y-tick-label clearance so "0" and "1" never collide
    assert!(top_p.axes.plot_box.bottom() <= host.plot_box.y - 12.0);
    assert!((top_p.axes.plot_box.height - 36.0).abs() < 1e-9);
    assert!(!rects_overlap(host.plot_box, top_p.axes.plot_box));
    assert!(!rects_overlap(right_p.axes.plot_box, top_p.axes.plot_box));
    assert!(rect_contains(canvas, top_p.axes.plot_box));

    // Title sits cleanly above top panel
    let title = host.title.as_ref().unwrap();
    assert!(title.y < top_p.axes.plot_box.y);
}

#[test]
fn narrow_marginal_panels_use_compact_tick_counts() {
    let mut fig = FigureSpec::subplots(1, 1);
    let ax = &mut fig.axes[0];
    ax.series
        .push(line_series(vec![0.0, 10.0], vec![0.0, 10.0], None));

    let mut right_ax = AxesSpec::new(10, ax.cell);
    right_ax.config.xlim = Some((0.0, 500.0));
    right_ax
        .series
        .push(line_series(vec![0.0, 500.0], vec![0.0, 10.0], None));
    ax.panels.push(plotato_core::PanelSpec {
        side: Side::Right,
        width_pt: 36.0,
        pad_pt: 4.4,
        axes: Box::new(right_ax),
        share: true,
    });

    let mut top_ax = AxesSpec::new(11, ax.cell);
    top_ax.config.ylim = Some((0.0, 500.0));
    top_ax
        .series
        .push(line_series(vec![0.0, 10.0], vec![0.0, 500.0], None));
    ax.panels.push(plotato_core::PanelSpec {
        side: Side::Top,
        width_pt: 36.0,
        pad_pt: 4.4,
        axes: Box::new(top_ax),
        share: true,
    });

    let layout = solve_layout(&fig).unwrap();
    let host = &layout.axes[0];
    let right_p = &host.panels[0];
    let top_p = &host.panels[1];

    assert!(
        (2..=3).contains(&right_p.axes.x_ticks.major.len()),
        "expected 2-3 x ticks on 36pt right panel, got {:?}",
        right_p.axes.x_ticks.major
    );
    assert!(
        (2..=3).contains(&top_p.axes.y_ticks.major.len()),
        "expected 2-3 y ticks on 36pt top panel, got {:?}",
        top_p.axes.y_ticks.major
    );
}

#[test]
fn hexbin_stem_pie_streamplot_patches_and_colorbar_norm() {
    let mut fig = FigureSpec::subplots(2, 2);
    fig.grid.share_x = ShareMode::None;
    fig.grid.share_y = ShareMode::None;

    // 0: HexBin + Log ColorNorm colorbar
    fig.axes[0].config.color_norm = plotato_core::ColorNorm::Log;
    fig.axes[0].series.push(SeriesSpec::HexBin {
        x: vec![1.0, 2.0, 5.0],
        y: vec![-2.0, 0.0, 4.0],
        gridsize: 10,
        colormap: "Fire".to_string(),
        vmin: Some(1.0),
        vmax: Some(100.0),
        norm: plotato_core::ColorNorm::Log,
        alpha: 1.0,
        label: None,
        zorder: 1,
    });
    fig.add_colorbar(
        GuideTarget::Axes(0),
        Side::Right,
        "Fire",
        1.0,
        100.0,
        Some("Counts"),
    );

    // 1: Stem + baseline
    fig.axes[1].series.push(SeriesSpec::Stem {
        x: vec![0.0, 1.0, 2.0],
        y: vec![3.0, 5.0, 4.0],
        baseline: 0.0,
        line_color: Color::BLACK,
        marker_color: Color::BLACK,
        linewidth: 1.2,
        markersize: 4.0,
        alpha: 1.0,
        label: None,
        zorder: 1,
    });

    // 2: Pie (square, [-1.2, 1.2], hidden cartesian ticks)
    fig.axes[2].series.push(SeriesSpec::Pie {
        values: vec![30.0, 50.0, 20.0],
        labels: vec!["A".into(), "B".into(), "C".into()],
        colors: vec![],
        explode: vec![],
        start_angle_deg: 90.0,
        show_pct: true,
        alpha: 1.0,
        zorder: 1,
    });

    // 3: StreamPlot + geometric PatchSpec (Rect) + HLine
    fig.axes[3].series.push(SeriesSpec::StreamPlot {
        x: vec![-3.0, 0.0, 3.0],
        y: vec![-2.0, 0.0, 2.0],
        u: vec![1.0; 9],
        v: vec![0.5; 9],
        nrows: 3,
        ncols: 3,
        density: 1.0,
        color: None,
        colormap: Some("Viridis".to_string()),
        linewidth: 1.0,
        arrow_size: 4.0,
        alpha: 1.0,
        label: None,
        zorder: 1,
        vmin: None,
        vmax: None,
        linewidth_range: None,
        density_y: None,
        linewidth_field: None,
    });
    fig.axes[3].patches.push(plotato_core::PatchSpec::Circle {
        cx: 4.0,
        cy: 3.0,
        radius: 1.0,
        facecolor: Color::BLACK,
        edgecolor: None,
        edgewidth: 0.6,
        alpha: 0.5,
        hatch: HatchPattern::None,
        zorder: None,
    });
    fig.axes[3].patches.push(plotato_core::PatchSpec::HLine {
        y: 0.0,
        xmin_frac: 0.0,
        xmax_frac: 1.0,
        color: Color::BLACK,
        linewidth: 0.8,
        linestyle: LineStyle::Dashed,
        alpha: 1.0,
        label: None,
        zorder: None,
        dash_pattern: None,
        dash_offset: None,
    });

    let layout = solve_layout(&fig).unwrap();

    // HexBin bounds + Log ColorNorm propagated to ColorbarLayout
    assert!(layout.axes[0].x_bounds.0 < 1.0 && layout.axes[0].x_bounds.1 > 5.0);
    assert!(layout.axes[0].y_bounds.0 < -2.0 && layout.axes[0].y_bounds.1 > 4.0);
    assert_eq!(layout.colorbars.len(), 1);
    assert_eq!(layout.colorbars[0].norm, plotato_core::ColorNorm::Log);

    // Stem includes baseline 0.0
    assert!(layout.axes[1].y_bounds.0 <= 0.0 && layout.axes[1].y_bounds.1 >= 5.0);

    // Pie is square, exact (-1.2, 1.2), and hides cartesian tick labels
    let pie_ax = &layout.axes[2];
    assert!((pie_ax.plot_box.width - pie_ax.plot_box.height).abs() < 1e-6);
    assert_eq!(pie_ax.x_bounds, (-1.2, 1.2));
    assert_eq!(pie_ax.y_bounds, (-1.2, 1.2));
    assert!(!pie_ax.show_x_ticklabels);
    assert!(!pie_ax.show_y_ticklabels);

    // StreamPlot + Circle patch at (4, 3) r=1 expands bounds to x<=5, y<=4
    assert!(layout.axes[3].x_bounds.0 <= -3.0 && layout.axes[3].x_bounds.1 >= 5.0);
    assert!(layout.axes[3].y_bounds.0 <= -2.0 && layout.axes[3].y_bounds.1 >= 4.0);

    // Empty axes with only HLine does not collapse
    let mut fig_hline = FigureSpec::subplots(1, 1);
    fig_hline.axes[0]
        .patches
        .push(plotato_core::PatchSpec::HLine {
            y: 5.0,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::BLACK,
            linewidth: 1.0,
            linestyle: LineStyle::Solid,
            alpha: 1.0,
            label: None,
            zorder: None,
            dash_pattern: None,
            dash_offset: None,
        });
    let lh = solve_layout(&fig_hline).unwrap();
    assert_eq!(lh.axes[0].x_bounds, (0.0, 1.0));
    assert_eq!(lh.axes[0].y_bounds, (0.0, 1.0));
}
