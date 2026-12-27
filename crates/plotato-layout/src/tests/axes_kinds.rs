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
        });
    let lh = solve_layout(&fig_hline).unwrap();
    assert_eq!(lh.axes[0].x_bounds, (0.0, 1.0));
    assert_eq!(lh.axes[0].y_bounds, (0.0, 1.0));
}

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

#[test]
fn tier2_regional_geo_bounds_and_label_gutter() {
    let mut fig = FigureSpec::subplots(1, 2);
    // Regional PlateCarree Europe without labels vs with labels
    fig.axes[0].projection = AxesProjection::Geo {
        projection: plotato_core::GeoProjection::PlateCarree,
        show_coastlines: true,
        show_graticules: true,
        ocean_color: None,
        land_color: None,
        show_borders: true,
        show_rivers: false,
        center_lon: 0.0,
        lonlim: Some((-15.0, 45.0)),
        latlim: Some((35.0, 70.0)),
        boundinglat: None,
        lon_step: Some(15.0),
        lat_step: Some(10.0),
        show_labels: true,
        show_lon_labels: None,
        show_lat_labels: None,
        dms: false,
        show_lakes: true,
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
    // Polar NorthPolarStereo with boundinglat = 60.0
    fig.axes[1].projection = AxesProjection::Geo {
        projection: plotato_core::GeoProjection::NorthPolarStereo { center_lon: 0.0 },
        show_coastlines: true,
        show_graticules: true,
        ocean_color: None,
        land_color: None,
        show_borders: false,
        show_rivers: false,
        center_lon: 0.0,
        lonlim: None,
        latlim: None,
        boundinglat: Some(60.0),
        lon_step: None,
        lat_step: None,
        show_labels: false,
        show_lon_labels: Some(true),
        show_lat_labels: Some(true),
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

    let layout = solve_layout(&fig).unwrap();
    let ax0 = &layout.axes[0];
    let ax1 = &layout.axes[1];

    // Regional extent bounds strictly tighter than full global [-180, 180] x [-90, 90]
    assert!((ax0.x_bounds.1 - ax0.x_bounds.0) < 100.0);
    assert!((ax0.y_bounds.1 - ax0.y_bounds.0) < 60.0);
    // Polar boundinglat=60 produces a symmetric square projected extent smaller than full hemisphere
    assert!((ax1.x_bounds.0 + ax1.x_bounds.1).abs() < 1e-6);
    assert!((ax1.y_bounds.0 + ax1.y_bounds.1).abs() < 1e-6);
    assert!(ax1.x_bounds.1 < 1.0);

    // Geo label gutter reserved: outer_box extends at least 22 pt left/right and 14 pt top/bottom
    assert!(ax0.plot_box.x - ax0.outer_box.x >= 21.9);
    assert!(ax0.outer_box.right() - ax0.plot_box.right() >= 21.9);
    assert!(ax0.plot_box.y - ax0.outer_box.y >= 13.9);
    assert!(ax0.outer_box.bottom() - ax0.plot_box.bottom() >= 13.9);
    assert!(!rects_overlap(ax0.outer_box, ax1.outer_box));
}

#[test]
fn tier2_declarative_locators_formatters_on_axes_and_colorbar() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 100.0], None));
    fig.axes[0].config.xlim = Some((0.0, 1.0));
    fig.axes[0].config.ylim = Some((0.0, 100.0));
    fig.axes[0].config.x_locator = Some(plotato_core::LocatorSpec::Multiple {
        base: 0.25,
        offset: 0.0,
    });
    fig.axes[0].config.x_formatter = Some(plotato_core::FormatterSpec::Percent {
        xmax: 1.0,
        decimals: Some(0),
        symbol: "%".into(),
    });
    // Explicit yticks with y_formatter (and no yticklabels) must still apply y_formatter
    fig.axes[0].config.yticks = Some(vec![0.0, 50.0, 100.0]);
    fig.axes[0].config.y_formatter = Some(plotato_core::FormatterSpec::Simple {
        precision: Some(1),
        zerotrim: false,
        prefix: "".into(),
        suffix: " K".into(),
    });

    fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Axes(0),
        side: Side::Right,
        colormap: "Fire".into(),
        vmin: 0.0,
        vmax: 1.0,
        label: Some("Ratio".into()),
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
        locator: Some(plotato_core::LocatorSpec::Linear { numticks: 3 }),
        formatter: Some(plotato_core::FormatterSpec::Percent {
            xmax: 1.0,
            decimals: Some(0),
            symbol: "%".into(),
        }),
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

    let layout = solve_layout(&fig).unwrap();
    let ax0 = &layout.axes[0];
    assert_eq!(
        ax0.x_ticks
            .major
            .iter()
            .map(|t| t.label.as_str())
            .collect::<Vec<_>>(),
        vec!["0%", "25%", "50%", "75%", "100%"]
    );
    assert_eq!(
        ax0.y_ticks
            .major
            .iter()
            .map(|t| t.label.as_str())
            .collect::<Vec<_>>(),
        vec!["0.0 K", "50.0 K", "100.0 K"]
    );

    let cb = &layout.colorbars[0];
    assert_eq!(
        cb.ticks
            .major
            .iter()
            .map(|t| t.label.as_str())
            .collect::<Vec<_>>(),
        vec!["0%", "50%", "100%"]
    );
}

#[test]
fn tier2_polar_config_and_taylor_q1_to_q4_layout() {
    let mut fig = FigureSpec::subplots(1, 3);
    fig.axes[0].projection = AxesProjection::Polar;
    fig.axes[0].config.polar.r0 = Some(2.0);
    fig.axes[0].config.polar.thetalim = Some((0.0, 180.0));
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.5], vec![3.0, 10.0], None));

    fig.axes[1].projection = AxesProjection::Taylor {
        quadrant: 4,
        std_max: Some(2.0),
        ref_std: Some(1.0),
        show_rmsd: true,
        corr_ticks: vec![0.0, 0.5, 0.9],
        theta_unit: Some("corr".into()),
        corr_label: Some("Correlation".into()),
    };

    fig.axes[2].projection = AxesProjection::Taylor {
        quadrant: 2,
        std_max: Some(2.0),
        ref_std: Some(1.0),
        show_rmsd: true,
        corr_ticks: Vec::new(),
        theta_unit: None,
        corr_label: None,
    };

    let layout = solve_layout(&fig).unwrap();
    // Polar honors r0 and thetalim
    assert!((layout.axes[0].y_bounds.0 - 2.0).abs() < 1e-9);
    assert!((layout.axes[0].x_bounds.1 - std::f64::consts::PI).abs() < 1e-9);

    // Taylor Q4 has full symmetric [-2, 2] x [-2, 2] bounds and extra corr_label breathing room
    assert_eq!(layout.axes[1].x_bounds, (-2.0, 2.0));
    assert_eq!(layout.axes[1].y_bounds, (-2.0, 2.0));
    assert!(layout.axes[1].outer_box.right() - layout.axes[1].plot_box.right() >= 15.9);
    assert!(layout.axes[1].plot_box.y - layout.axes[1].outer_box.y >= 11.9);

    // Taylor Q2 has [-2, 2] x [0, 2] bounds and 2:1 aspect
    assert_eq!(layout.axes[2].x_bounds, (-2.0, 2.0));
    assert_eq!(layout.axes[2].y_bounds, (0.0, 2.0));
    let q2_aspect = layout.axes[2].plot_box.width / layout.axes[2].plot_box.height;
    assert!((q2_aspect - 2.0).abs() < 1e-6);
}

#[test]
fn outer_guide_alignment_colorbar_and_legend() {
    use plotato_core::GuideAlign;

    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], Some("A")));
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![1.0, 0.0], Some("B")));

    let entries = fig.axes[0].auto_legend_entries();

    let make_cb = |side: Side, align: GuideAlign| GuideSpec::Colorbar {
        target: GuideTarget::Axes(0),
        side,
        colormap: "Viridis".to_string(),
        vmin: 0.0,
        vmax: 1.0,
        label: None,
        ticks: None,
        width_pt: None,
        pad_pt: None,
        extend: ColorbarExtend::Neither,
        inset: None,
        norm: None,
        length_frac: Some(0.5),
        draw_edges: false,
        reverse: false,
        tick_loc: None,
        locator: None,
        formatter: None,
        align,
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
    };

    // Right-side colorbars aligned top (Start) and bottom (End)
    fig.guides.push(make_cb(Side::Right, GuideAlign::Start));
    fig.guides.push(make_cb(Side::Right, GuideAlign::End));
    // Top-side colorbars aligned left (Start) and right (End)
    fig.guides.push(make_cb(Side::Top, GuideAlign::Start));
    fig.guides.push(make_cb(Side::Top, GuideAlign::End));

    // Outer legends aligned right (bottom side) and bottom (left side)
    fig.guides.push(GuideSpec::Legend {
        target: GuideTarget::Axes(0),
        loc: LegendLocation::OuterBottom,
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
        align: GuideAlign::End,
        fancybox: None,
        shadow: false,
        columnspacing_pt: None,
        pad_pt: None,
        bbox_to_anchor: None,
        bbox_to_anchor_size: None,
        label_color: None,
        title_color: None,
        id: None,
    });
    fig.guides.push(GuideSpec::Legend {
        target: GuideTarget::Axes(0),
        loc: LegendLocation::OuterLeft,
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
        align: GuideAlign::End,
        fancybox: None,
        shadow: false,
        columnspacing_pt: None,
        pad_pt: None,
        bbox_to_anchor: None,
        bbox_to_anchor_size: None,
        label_color: None,
        title_color: None,
        id: None,
    });

    let layout = solve_layout(&fig).unwrap();
    let pb = layout.axes[0].plot_box;

    // Vertical right-side colorbars: Start -> top flush, End -> bottom flush
    let cb_right_top = &layout.colorbars[0].bar_rect;
    let cb_right_bot = &layout.colorbars[1].bar_rect;
    assert!((cb_right_top.y - pb.y).abs() < 1e-6);
    assert!((cb_right_top.height - 0.5 * pb.height).abs() < 1e-6);
    assert!((cb_right_bot.bottom() - pb.bottom()).abs() < 1e-6);
    assert!((cb_right_bot.height - 0.5 * pb.height).abs() < 1e-6);

    // Horizontal top-side colorbars: Start -> left flush, End -> right flush
    let cb_top_left = &layout.colorbars[2].bar_rect;
    let cb_top_right = &layout.colorbars[3].bar_rect;
    assert!((cb_top_left.x - pb.x).abs() < 1e-6);
    assert!((cb_top_left.width - 0.5 * pb.width).abs() < 1e-6);
    assert!((cb_top_right.right() - pb.right()).abs() < 1e-6);
    assert!((cb_top_right.width - 0.5 * pb.width).abs() < 1e-6);

    // Outer legends: bottom-right flush and left-bottom flush
    let leg_bot_right = &layout.legends[0].box_rect;
    let leg_left_bot = &layout.legends[1].box_rect;
    assert!((leg_bot_right.right() - pb.right()).abs() < 1e-6);
    assert!((leg_left_bot.bottom() - pb.bottom()).abs() < 1e-6);
}

#[test]
fn curved_geo_edge_labels_zero_overlap_and_cardinal_priority() {
    use plotato_core::GeoLabelSides;
    use plotato_geo::GeoProjection;

    type GeoLabelCase<'a> = (
        &'a str,
        GeoProjection,
        Option<(f64, f64)>,
        Option<(f64, f64)>,
        Option<f64>,
        bool,
        f64,
        f64,
        GeoLabelSides,
        GeoLabelSides,
    );
    let cases: &[GeoLabelCase<'_>] = &[
        (
            "robinson_global_dense",
            GeoProjection::Robinson,
            None,
            None,
            None,
            true,
            15.0,
            15.0,
            GeoLabelSides::BOTTOM_TOP,
            GeoLabelSides::LEFT_RIGHT,
        ),
        (
            "mollweide_global_dense",
            GeoProjection::Mollweide,
            None,
            None,
            None,
            true,
            20.0,
            15.0,
            GeoLabelSides::BOTTOM,
            GeoLabelSides::LEFT_RIGHT,
        ),
        (
            "equal_earth_global",
            GeoProjection::EqualEarth,
            None,
            None,
            None,
            true,
            20.0,
            15.0,
            GeoLabelSides::BOTTOM_TOP,
            GeoLabelSides::LEFT_RIGHT,
        ),
        (
            "lcc_wedge_us",
            GeoProjection::LambertConformal {
                center_lon: -96.0,
                center_lat: 39.0,
                std_parallels: (33.0, 45.0),
            },
            Some((-125.0, -65.0)),
            Some((24.0, 50.0)),
            None,
            true,
            10.0,
            5.0,
            GeoLabelSides::BOTTOM_TOP,
            GeoLabelSides::LEFT_RIGHT,
        ),
        (
            "lcc_tight_zoom",
            GeoProjection::LambertConformal {
                center_lon: -96.0,
                center_lat: 39.0,
                std_parallels: (33.0, 45.0),
            },
            Some((-100.0, -92.0)),
            Some((36.0, 42.0)),
            None,
            true,
            1.0,
            1.0,
            GeoLabelSides::BOTTOM_TOP,
            GeoLabelSides::LEFT_RIGHT,
        ),
        (
            "npstere_circle_dense",
            GeoProjection::NorthPolarStereo { center_lon: 0.0 },
            None,
            None,
            Some(60.0),
            true,
            15.0,
            15.0,
            GeoLabelSides::ALL,
            GeoLabelSides::NONE,
        ),
        (
            "spstere_wedge",
            GeoProjection::SouthPolarStereo { center_lon: 0.0 },
            Some((-60.0, 60.0)),
            Some((-80.0, -50.0)),
            None,
            true,
            15.0,
            10.0,
            GeoLabelSides::BOTTOM_TOP,
            GeoLabelSides::LEFT_RIGHT,
        ),
        (
            "ortho_tilted",
            GeoProjection::Orthographic {
                center_lon: -30.0,
                center_lat: 35.0,
            },
            None,
            None,
            None,
            true,
            15.0,
            15.0,
            GeoLabelSides::BOTTOM_TOP,
            GeoLabelSides::LEFT_RIGHT,
        ),
        (
            "plate_carree_tight_dms",
            GeoProjection::PlateCarree,
            Some((-5.0, 5.0)),
            Some((45.0, 55.0)),
            None,
            true,
            1.5,
            1.5,
            GeoLabelSides::BOTTOM_TOP,
            GeoLabelSides::LEFT_RIGHT,
        ),
    ];

    for &(name, proj, lonlim, latlim, blat, round_b, lon_s, lat_s, lon_sides, lat_sides) in cases {
        for &rotate_labels in &[false, true] {
            let mut fig = FigureSpec::subplots(1, 1);
            fig.size_in = Some((4.8, 3.2));
            let mut p = AxesProjection::geo(proj);
            if let AxesProjection::Geo {
                lonlim: ref mut ll,
                latlim: ref mut la,
                boundinglat: ref mut bl,
                lon_step: ref mut ls,
                lat_step: ref mut lats,
                show_labels: ref mut sl,
                lon_label_sides: ref mut lls,
                lat_label_sides: ref mut lats_s,
                dms: ref mut dms_f,
                round_boundary: ref mut rb,
                rotate_labels: ref mut rl,
                ..
            } = p
            {
                *ll = lonlim;
                *la = latlim;
                *bl = blat;
                *ls = Some(lon_s);
                *lats = Some(lat_s);
                *sl = true;
                *lls = Some(lon_sides);
                *lats_s = Some(lat_sides);
                *dms_f = name.contains("dms");
                *rb = round_b;
                *rl = rotate_labels;
            }
            fig.axes[0].projection = p;

            let layout = solve_layout(&fig).unwrap();
            let labels = &layout.axes[0].geo_labels;
            assert!(
                !labels.is_empty(),
                "expected geo labels for case={name}, rotate={rotate_labels}"
            );
            assert!(
                crate::geo_labels_have_zero_overlap(labels),
                "bounding-box overlap detected in case={name}, rotate={rotate_labels}: {labels:?}"
            );
            for lbl in labels {
                assert!(lbl.x.is_finite() && lbl.y.is_finite());
                assert!(lbl.rotation_deg > -90.0 - 1e-6 && lbl.rotation_deg <= 90.0 + 1e-6);
                let allowed = if lbl.is_lon { lon_sides } else { lat_sides };
                assert!(
                    allowed.contains_side(lbl.side),
                    "label {} placed on disallowed side {} in case={name}",
                    lbl.text,
                    lbl.side
                );
            }
            // Verify rotated LCC wedge actually produces non-zero tangent angles
            if name == "lcc_wedge_us" && rotate_labels {
                assert!(
                    labels.iter().any(|l| l.rotation_deg.abs() > 3.0),
                    "expected tangent-aligned rotation on LCC curved wedge"
                );
            }
            // Verify cardinal labels 0° / 90° / 180° survive dense thinning on global Robinson
            if name == "robinson_global_dense" && !rotate_labels {
                assert!(
                    labels.iter().any(|l| l.is_lon && l.text == "0°"),
                    "cardinal 0° must survive dense thinning"
                );
                assert!(
                    labels.iter().any(|l| !l.is_lon && l.text == "0°"),
                    "equator 0° must survive dense thinning"
                );
            }
            // Verify cardinal labels 0°, 90°E, 90°W, 180° survive dense polar rim thinning
            if name == "npstere_circle_dense" && !rotate_labels {
                for expected in ["0°", "90°E", "90°W", "180°"] {
                    assert!(
                        labels.iter().any(|l| l.text == expected),
                        "polar cardinal {expected} should survive thinning"
                    );
                }
            }
        }
    }
}
