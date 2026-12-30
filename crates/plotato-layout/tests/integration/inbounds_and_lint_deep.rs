use plotato_core::{
    BoxGroupData, ColorbarExtend, FigureSpec, SeriesSpec, StepMode, ViolinGroupData, ViolinSide,
};
use plotato_layout::{QaSeverity, check_figure, solve_layout};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape};

#[test]
fn inbounds_recomputes_y_and_x_bounds_across_all_series_variants() {
    let mut fig = FigureSpec::subplots(3, 3);
    fig.size_in = Some((12.0, 9.0));

    // 0: Line + Scatter + FillBetween + ErrorBar with explicit xlim -> inbounds recomputes ylim
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.config.inbounds = true;
        ax.config.xlim = Some((1.0, 3.0));
        ax.series.push(SeriesSpec::Line {
            x: vec![0.0, 1.0, 2.0, 3.0, 4.0],
            y: vec![100.0, 2.0, 5.0, 3.0, -100.0],
            color: Color::from_hex("#2563eb").unwrap(),
            linewidth: 1.2,
            linestyle: LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::None,
            markersize: 4.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            label: None,
            zorder: 1,
            step: StepMode::None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        ax.series.push(SeriesSpec::Scatter {
            x: vec![0.0, 1.5, 2.5, 5.0],
            y: vec![50.0, 1.5, 4.5, -50.0],
            sizes: vec![20.0; 4],
            color: Color::from_hex("#dc2626").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 2,
            source_len: None,
            source_indices: None,
        });
        ax.series.push(SeriesSpec::FillBetween {
            x: vec![0.0, 1.5, 2.5, 4.0],
            y1: vec![80.0, 1.0, 2.0, -80.0],
            y2: vec![90.0, 3.0, 4.0, -70.0],
            color: Color::from_hex("#93c5fd").unwrap(),
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 0.3,
            label: None,
            zorder: 0,
            hatch: HatchPattern::None,
        });
        ax.series.push(SeriesSpec::ErrorBar {
            x: vec![0.0, 2.0, 4.0],
            y: vec![99.0, 3.0, -99.0],
            xerr: Some(vec![0.1; 3]),
            yerr: Some(vec![0.5; 3]),
            xerr_low: Some(vec![0.1; 3]),
            yerr_low: Some(vec![0.5; 3]),
            color: Color::BLACK,
            ecolor: Some(Color::BLACK),
            linewidth: 1.0,
            elinewidth: Some(1.0),
            capsize: 3.0,
            capthick: Some(1.0),
            marker: MarkerShape::None,
            markersize: 3.0,
            alpha: 1.0,
            label: None,
            zorder: 3,
        });
    }

    // 1: Line + Scatter with explicit ylim -> inbounds recomputes xlim
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.config.inbounds = true;
        ax.config.ylim = Some((1.0, 4.0));
        ax.series.push(SeriesSpec::Line {
            x: vec![-100.0, 1.0, 2.0, 3.0, 100.0],
            y: vec![50.0, 1.5, 3.5, 2.5, -50.0],
            color: Color::from_hex("#2563eb").unwrap(),
            linewidth: 1.2,
            linestyle: LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::None,
            markersize: 4.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            label: None,
            zorder: 1,
            step: StepMode::None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        ax.series.push(SeriesSpec::Scatter {
            x: vec![-50.0, 1.2, 2.8, 50.0],
            y: vec![20.0, 2.0, 3.0, -20.0],
            sizes: vec![16.0; 4],
            color: Color::from_hex("#dc2626").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Square,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 2,
            source_len: None,
            source_indices: None,
        });
    }

    // 2: Vertical Bar + Stem with xlim inbounds
    {
        let ax = fig.axes_mut(2).unwrap();
        ax.config.inbounds = true;
        ax.config.xlim = Some((0.5, 2.5));
        ax.series.push(SeriesSpec::Bar {
            positions: vec![0.0, 1.0, 2.0, 3.0],
            heights: vec![100.0, 4.0, 6.0, 200.0],
            width: 0.6,
            bottoms: None,
            color: Color::from_hex("#2563eb").unwrap(),
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            horizontal: false,
            zorder: 1,
            hatch: HatchPattern::None,
            category_labels: None,
        });
        ax.series.push(SeriesSpec::Stem {
            x: vec![0.0, 1.5, 3.0],
            y: vec![90.0, 5.0, 80.0],
            baseline: 0.0,
            line_color: Color::BLACK,
            marker_color: Color::BLACK,
            linewidth: 1.0,
            markersize: 4.0,
            alpha: 1.0,
            label: None,
            zorder: 2,
        });
    }

    // 3: Horizontal Bar + Horizontal BoxPlot + Horizontal ViolinPlot with ylim inbounds
    {
        let ax = fig.axes_mut(3).unwrap();
        ax.config.inbounds = true;
        ax.config.ylim = Some((0.5, 2.5));
        ax.series.push(SeriesSpec::Bar {
            positions: vec![0.0, 1.0, 2.0, 3.0],
            heights: vec![100.0, 3.0, 5.0, 200.0],
            width: 0.5,
            bottoms: None,
            color: Color::from_hex("#16a34a").unwrap(),
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            horizontal: true,
            zorder: 1,
            hatch: HatchPattern::None,
            category_labels: None,
        });
        ax.series.push(SeriesSpec::BoxPlot {
            positions: vec![0.0, 1.5, 4.0],
            groups: vec![
                BoxGroupData {
                    values: vec![80.0, 90.0, 100.0],
                    label: None,
                },
                BoxGroupData {
                    values: vec![1.0, 2.0, 3.0, 4.0],
                    label: None,
                },
                BoxGroupData {
                    values: vec![-50.0, -40.0, -30.0],
                    label: None,
                },
            ],
            width: 0.4,
            color: Color::from_hex("#60a5fa").unwrap(),
            edgecolor: Color::BLACK,
            show_fliers: true,
            show_means: false,
            horizontal: true,
            alpha: 0.8,
            label: None,
            hatch: HatchPattern::None,
            zorder: 2,
        });
        ax.series.push(SeriesSpec::ViolinPlot {
            positions: vec![0.0, 2.0, 5.0],
            groups: vec![
                ViolinGroupData {
                    values: vec![70.0, 80.0, 90.0],
                    label: None,
                },
                ViolinGroupData {
                    values: vec![1.5, 2.5, 3.5],
                    label: None,
                },
                ViolinGroupData {
                    values: vec![-60.0, -50.0, -40.0],
                    label: None,
                },
            ],
            width: 0.4,
            color: Color::from_hex("#34d399").unwrap(),
            edgecolor: Color::BLACK,
            show_box: true,
            show_median: true,
            horizontal: true,
            side: ViolinSide::Both,
            alpha: 0.7,
            label: None,
            zorder: 3,
        });
    }

    // 4: Vertical BoxPlot + ViolinPlot + Histogram with xlim inbounds
    {
        let ax = fig.axes_mut(4).unwrap();
        ax.config.inbounds = true;
        ax.config.xlim = Some((0.5, 2.5));
        ax.series.push(SeriesSpec::BoxPlot {
            positions: vec![0.0, 1.5, 4.0],
            groups: vec![
                BoxGroupData {
                    values: vec![100.0, 120.0],
                    label: None,
                },
                BoxGroupData {
                    values: vec![2.0, 3.0, 4.0, 5.0],
                    label: None,
                },
                BoxGroupData {
                    values: vec![-100.0, -90.0],
                    label: None,
                },
            ],
            width: 0.4,
            color: Color::from_hex("#60a5fa").unwrap(),
            edgecolor: Color::BLACK,
            show_fliers: true,
            show_means: false,
            horizontal: false,
            alpha: 0.8,
            label: None,
            hatch: HatchPattern::None,
            zorder: 1,
        });
        ax.series.push(SeriesSpec::ViolinPlot {
            positions: vec![0.0, 2.0, 5.0],
            groups: vec![
                ViolinGroupData {
                    values: vec![90.0, 110.0],
                    label: None,
                },
                ViolinGroupData {
                    values: vec![1.0, 2.0, 3.0],
                    label: None,
                },
                ViolinGroupData {
                    values: vec![-90.0, -80.0],
                    label: None,
                },
            ],
            width: 0.4,
            color: Color::from_hex("#34d399").unwrap(),
            edgecolor: Color::BLACK,
            show_box: true,
            show_median: true,
            horizontal: false,
            side: ViolinSide::Both,
            alpha: 0.7,
            label: None,
            zorder: 2,
        });
        ax.series.push(SeriesSpec::Histogram {
            values: vec![0.0, 1.0, 1.5, 2.0, 2.2, 5.0],
            bins: 6,
            range: None,
            density: false,
            cumulative: false,
            horizontal: false,
            color: Color::from_hex("#a855f7").unwrap(),
            edgecolor: None,
            alpha: 0.7,
            label: None,
            zorder: 0,
            hatch: HatchPattern::None,
        });
    }

    // 5: Quiver + Barbs + Contour + TriColor with xlim inbounds
    {
        let ax = fig.axes_mut(5).unwrap();
        ax.config.inbounds = true;
        ax.config.xlim = Some((0.5, 2.5));
        ax.series.push(SeriesSpec::Quiver {
            x: vec![0.0, 1.0, 2.0, 5.0],
            y: vec![100.0, 1.0, 3.0, -100.0],
            u: vec![1.0; 4],
            v: vec![1.0; 4],
            color: Color::BLACK,
            scale: None,
            linewidth: 1.0,
            head_length: 5.0,
            head_width: 3.0,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        ax.series.push(SeriesSpec::Barbs {
            x: vec![0.0, 1.5, 5.0],
            y: vec![80.0, 2.5, -80.0],
            u: vec![10.0; 3],
            v: vec![5.0; 3],
            color: Color::BLACK,
            length_pt: 12.0,
            linewidth: 1.0,
            alpha: 1.0,
            label: None,
            zorder: 2,
            increments: None,
            flip_barb: None,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
        });
        ax.series.push(SeriesSpec::Contour {
            x: vec![0.0, 1.5, 3.0],
            y: vec![0.0, 2.0, 4.0],
            z: vec![0.0; 9],
            nrows: 3,
            ncols: 3,
            levels: vec![0.5],
            filled: false,
            colormap: "Viridis".into(),
            vmin: None,
            vmax: None,
            extend: ColorbarExtend::Neither,
            linewidth: 1.0,
            linewidths: None,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        ax.series.push(SeriesSpec::TriColor {
            x: vec![0.0, 1.0, 2.0, 5.0],
            y: vec![50.0, 1.0, 3.0, -50.0],
            z: vec![0.0, 0.5, 1.0, 0.2],
            triangles: None,
            colormap: "Viridis".into(),
            vmin: None,
            vmax: None,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 0.8,
            label: None,
            zorder: 0,
        });
    }

    // 6: Lint checks for truncated bar axis + red-green collision
    {
        let ax = fig.axes_mut(6).unwrap();
        ax.series.push(SeriesSpec::Bar {
            positions: vec![0.0, 1.0],
            heights: vec![5.0, 6.0],
            width: 0.6,
            bottoms: None,
            color: Color::from_hex("#ff0000").unwrap(),
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: Some("Red".into()),
            horizontal: false,
            zorder: 1,
            hatch: HatchPattern::None,
            category_labels: None,
        });
        ax.series.push(SeriesSpec::Line {
            x: vec![0.0, 1.0],
            y: vec![4.0, 7.0],
            color: Color::from_hex("#00aa00").unwrap(),
            linewidth: 1.2,
            linestyle: LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::None,
            markersize: 4.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            label: Some("Green".into()),
            zorder: 2,
            step: StepMode::None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        ax.config.ylim = Some((2.0, 8.0));
    }

    let layout = solve_layout(&fig).unwrap();
    let yb0 = layout.axes[0].y_bounds;
    assert!(
        yb0.0 > -10.0 && yb0.1 < 15.0,
        "expected inbounds y, got {yb0:?}"
    );
    let xb1 = layout.axes[1].x_bounds;
    assert!(
        xb1.0 > -10.0 && xb1.1 < 15.0,
        "expected inbounds x, got {xb1:?}"
    );
    let yb2 = layout.axes[2].y_bounds;
    assert!(yb2.1 < 20.0, "expected inbounds bar y, got {yb2:?}");
    let xb3 = layout.axes[3].x_bounds;
    assert!(xb3.1 < 20.0, "expected inbounds barh x, got {xb3:?}");

    let report = check_figure(&fig);
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.severity == QaSeverity::Warning || f.severity == QaSeverity::Info)
    );
}
