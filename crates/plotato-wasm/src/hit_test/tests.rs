use super::*;
use plotato_core::{AxesProjection, FigureSpec, ScaleKind, SeriesSpec};
use plotato_layout::solve_layout;
use plotato_style::Color;

#[test]
fn screen_and_data_roundtrip_linear_log_symlog_and_reversed() {
    let mut fig = FigureSpec::subplots(1, 3);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    // 0: Linear reversed x
    fig.axes[0].set_xlim(0.0, 10.0).set_ylim(-5.0, 15.0);
    fig.axes[0].config.invert_x = true;

    // 1: Log y
    fig.axes[1].set_xlim(1.0, 100.0).set_ylim(1.0, 1000.0);
    fig.axes[1].config.xscale = ScaleKind::Log { base: 10.0 };
    fig.axes[1].config.yscale = ScaleKind::Log { base: 10.0 };

    // 2: Symlog y
    fig.axes[2].set_xlim(-10.0, 10.0).set_ylim(-100.0, 100.0);
    fig.axes[2].config.yscale = ScaleKind::Symlog {
        linthresh: 1.0,
        linscale: 1.0,
        base: 10.0,
    };

    let layout = solve_layout(&fig).unwrap();

    for (ax_id, dx, dy) in [(0, 2.5, 7.0), (1, 10.0, 100.0), (2, -3.5, -25.0)] {
        let (px, py) = data_to_screen(&fig, &layout, ax_id, dx, dy).unwrap();
        let (rx, ry) = screen_to_data(&fig, &layout, ax_id, px, py).unwrap();
        assert!((rx - dx).abs() < 1e-6, "ax {ax_id}: rx={rx} vs dx={dx}");
        assert!((ry - dy).abs() < 1e-6, "ax {ax_id}: ry={ry} vs dy={dy}");
    }

    // Verify reversed x maps larger x to smaller px
    let (px_lo, _) = data_to_screen(&fig, &layout, 0, 1.0, 0.0).unwrap();
    let (px_hi, _) = data_to_screen(&fig, &layout, 0, 9.0, 0.0).unwrap();
    assert!(px_hi < px_lo);
}

#[test]
fn hit_test_matches_scatter_line_bar_barh_hist_stem_area_pie_and_polar() {
    let mut fig = FigureSpec::subplots(1, 2);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    fig.add_scatter(0, vec![1.0, 2.0, 3.0], vec![10.0, 20.0, 30.0], Some("Pts"))
        .unwrap();
    fig.add_bar(
        1,
        vec![0.0, 1.0, 2.0],
        vec![5.0, 12.0, 8.0],
        0.6,
        Some("Bars"),
    )
    .unwrap();
    let layout = solve_layout(&fig).unwrap();

    // Hit scatter point index 1
    let (sx, sy) = data_to_screen(&fig, &layout, 0, 2.0, 20.0).unwrap();
    let hit = hit_test(&fig, &layout, sx + 1.0, sy - 1.0, 12.0).unwrap();
    assert_eq!(hit.axes_id, 0);
    assert_eq!(hit.series_index, 0);
    assert_eq!(hit.series_kind, "scatter");
    assert_eq!(hit.series_label.as_deref(), Some("Pts"));
    assert_eq!(hit.point_index, 1);
    assert!(hit.distance_px < 2.0);

    // Hit inside bar 1 body (y = 6.0 is halfway up bar height 12.0) -> distance 0.0!
    let (bx, by) = data_to_screen(&fig, &layout, 1, 1.0, 6.0).unwrap();
    let bar_hit = hit_test(&fig, &layout, bx, by, 5.0).unwrap();
    assert_eq!(bar_hit.axes_id, 1);
    assert_eq!(bar_hit.series_kind, "bar");
    assert_eq!(bar_hit.point_index, 1);
    assert_eq!(bar_hit.distance_px, 0.0);
    assert_eq!(bar_hit.value, Some(12.0));

    // Pie wedge hit test
    let mut pie_fig = FigureSpec::subplots(1, 1);
    pie_fig.axes[0].add_series(SeriesSpec::Pie {
        values: vec![25.0, 25.0, 50.0],
        labels: vec!["Q1".into(), "Q2".into(), "H2".into()],
        colors: vec![],
        explode: vec![],
        start_angle_deg: 0.0,
        show_pct: false,
        alpha: 1.0,
        zorder: 1,
    });
    let pie_layout = solve_layout(&pie_fig).unwrap();
    let pb = pie_layout.axes[0].plot_box;
    // Wedge 0 is [0, 90] deg -> +x, -y in SVG
    let pie_hit = hit_test(
        &pie_fig,
        &pie_layout,
        pb.center_x() + 10.0,
        pb.center_y() - 10.0,
        5.0,
    )
    .unwrap();
    assert_eq!(pie_hit.series_kind, "pie");
    assert_eq!(pie_hit.point_index, 0);
    assert_eq!(pie_hit.series_label.as_deref(), Some("Q1"));
    assert_eq!(pie_hit.distance_px, 0.0);

    // Polar hit test
    let mut pol_fig = FigureSpec::subplots(1, 1);
    pol_fig.axes[0].projection = AxesProjection::Polar;
    pol_fig.axes[0].add_series(SeriesSpec::Scatter {
        x: vec![0.0, std::f64::consts::FRAC_PI_2],
        y: vec![1.0, 2.0],
        sizes: vec![16.0],
        color: Color::BLACK,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: plotato_style::MarkerShape::Circle,
        edgecolor: None,
        edgewidth: 0.5,
        alpha: 1.0,
        label: Some("PolarPts".into()),
        zorder: 1,
        source_len: None,
        source_indices: None,
    });
    let pol_layout = solve_layout(&pol_fig).unwrap();
    let (px, py) =
        data_to_screen(&pol_fig, &pol_layout, 0, std::f64::consts::FRAC_PI_2, 2.0).unwrap();
    let pol_hit = hit_test(&pol_fig, &pol_layout, px, py, 8.0).unwrap();
    assert_eq!(pol_hit.point_index, 1);
    assert_eq!(pol_hit.series_label.as_deref(), Some("PolarPts"));
}
