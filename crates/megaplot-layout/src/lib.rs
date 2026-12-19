//! Deterministic, renderer-independent figure layout engine for MegaPlot.

pub mod bounds;
pub mod guides;
pub mod solver;
pub mod types;

pub use types::*;

use megaplot_core::FigureSpec;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum LayoutError {
    #[error("invalid grid configuration: {0}")]
    InvalidGrid(String),
    #[error("axes cell out of bounds: {0}")]
    CellOutOfBounds(String),
}

/// Deterministically solve figure geometry, data bounds, shared ticks, outer colorbars & legends.
pub fn solve_layout(spec: &FigureSpec) -> Result<LayoutResult, LayoutError> {
    solver::solve(spec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use megaplot_core::{
        AbcConfig, AbcLocation, AxesProjection, AxesSpec, BoxGroupData, Camera3D, FigureSpec,
        GridCell, GuideSpec, GuideTarget, Interpolation, LegendEntry, LegendLocation,
        LegendSwatchKind, ScaleKind, SeriesSpec, ShareMode, Side, StepMode, ViolinGroupData,
    };
    use megaplot_style::{Color, LineStyle, MarkerShape, TextAlign, inches_to_pt};

    fn rects_overlap(a: Rect, b: Rect) -> bool {
        let eps = 1e-6;
        a.x + eps < b.right()
            && b.x + eps < a.right()
            && a.y + eps < b.bottom()
            && b.y + eps < a.bottom()
    }

    fn rect_contains(outer: Rect, inner: Rect) -> bool {
        let eps = 1e-6;
        inner.x + eps >= outer.x
            && inner.y + eps >= outer.y
            && inner.right() <= outer.right() + eps
            && inner.bottom() <= outer.bottom() + eps
    }

    fn line_series(x: Vec<f64>, y: Vec<f64>, label: Option<&str>) -> SeriesSpec {
        SeriesSpec::Line {
            x,
            y,
            label: label.map(ToOwned::to_owned),
            color: Color::BLACK,
            linewidth: 1.45,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 4.0,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 1,
        }
    }

    #[test]
    fn single_1x1_with_labels_colorbar_and_inner_legend() {
        let mut fig = FigureSpec::subplots(1, 1);
        let ax = &mut fig.axes[0];
        ax.config.title = Some("Signal Response".to_string());
        ax.config.xlabel = Some("Time (s)".to_string());
        ax.config.ylabel = Some("Amplitude (V)".to_string());
        ax.series
            .push(line_series(vec![0.0, 10.0], vec![0.0, 20.0], Some("Channel A")));

        fig.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Axes(0),
            side: Side::Right,
            colormap: "Fire".to_string(),
            vmin: 0.0,
            vmax: 1.0,
            label: Some("Intensity".to_string()),
            ticks: None,
            width_pt: None,
            pad_pt: None,
        });
        fig.guides.push(GuideSpec::Legend {
            target: GuideTarget::Axes(0),
            loc: LegendLocation::UpperRight,
            entries: vec![LegendEntry {
                label: "Channel A".to_string(),
                color: Color::BLACK,
                kind: LegendSwatchKind::Line {
                    linewidth: 1.45,
                    linestyle: LineStyle::Solid,
                    marker: MarkerShape::None,
                },
            }],
            title: None,
            ncols: None,
            frameon: None,
            fontsize: None,
        });

        let layout = solve_layout(&fig).expect("1x1 layout should succeed");
        assert_eq!(layout.axes.len(), 1);
        let ax_l = &layout.axes[0];

        // Auto refwidth = 2.7 in = 194.4 pt, aspect = 4/3 -> height = 145.8 pt
        assert!((ax_l.plot_box.width - 194.4).abs() < 1e-6);
        assert!((ax_l.plot_box.height - 145.8).abs() < 1e-6);

        // 5% UltraPlot data margins on [0, 10] and [0, 20]
        assert!((ax_l.x_bounds.0 - (-0.5)).abs() < 1e-9);
        assert!((ax_l.x_bounds.1 - 10.5).abs() < 1e-9);
        assert!((ax_l.y_bounds.0 - (-1.0)).abs() < 1e-9);
        assert!((ax_l.y_bounds.1 - 21.0).abs() < 1e-9);

        // Positioned texts
        let title = ax_l.title.as_ref().unwrap();
        let xlabel = ax_l.xlabel.as_ref().unwrap();
        let ylabel = ax_l.ylabel.as_ref().unwrap();
        assert!(title.y < ax_l.plot_box.y);
        assert!(xlabel.y > ax_l.plot_box.bottom());
        assert!(ylabel.x < ax_l.plot_box.x);
        assert!((ylabel.rotation_deg - (-90.0)).abs() < 1e-6);

        // Colorbar right of plot_box, 14.4 pt wide
        assert_eq!(layout.colorbars.len(), 1);
        let cb = &layout.colorbars[0];
        assert!((cb.bar_rect.width - 14.4).abs() < 1e-6);
        assert!((cb.bar_rect.height - ax_l.plot_box.height).abs() < 1e-6);
        assert!(cb.bar_rect.x > ax_l.plot_box.right());
        assert!(!rects_overlap(ax_l.plot_box, cb.bar_rect));
        assert!(cb.bar_rect.right() < layout.figure_width_pt);

        // Inner legend strictly inside plot_box, swatch width = 14.0 pt
        assert_eq!(layout.legends.len(), 1);
        let leg = &layout.legends[0];
        assert!(rect_contains(ax_l.plot_box, leg.box_rect));
        assert_eq!(leg.items.len(), 1);
        assert!((leg.items[0].swatch_rect.width - 14.0).abs() < 1e-6);
    }

    #[test]
    fn grid_2x2_shared_axes_span_labels_and_abc() {
        let mut fig = FigureSpec::subplots(2, 2);
        fig.suptitle = Some("2x2 Shared Experiment".to_string());
        fig.abc = Some(AbcConfig {
            style: "(a)".to_string(),
            loc: AbcLocation::UpperLeftOuter,
        });

        // Different data ranges per subplot to verify synchronization
        fig.axes[0]
            .series
            .push(line_series(vec![0.0, 4.0], vec![0.0, 10.0], None));
        fig.axes[1]
            .series
            .push(line_series(vec![0.0, 10.0], vec![5.0, 20.0], None));
        fig.axes[2]
            .series
            .push(line_series(vec![2.0, 8.0], vec![-4.0, 4.0], None));
        fig.axes[3]
            .series
            .push(line_series(vec![1.0, 5.0], vec![0.0, 8.0], None));

        for ax in &mut fig.axes {
            ax.config.xlabel = Some("Time (s)".to_string());
            ax.config.ylabel = Some("Value".to_string());
        }

        let layout = solve_layout(&fig).expect("2x2 layout should succeed");
        assert!(layout.suptitle.is_some());
        assert_eq!(layout.axes.len(), 4);

        // Interior tick label hiding (Auto mode)
        assert!(!layout.axes[0].show_x_ticklabels);
        assert!(layout.axes[0].show_y_ticklabels);
        assert!(!layout.axes[1].show_x_ticklabels);
        assert!(!layout.axes[1].show_y_ticklabels);
        assert!(layout.axes[2].show_x_ticklabels);
        assert!(layout.axes[2].show_y_ticklabels);
        assert!(layout.axes[3].show_x_ticklabels);
        assert!(!layout.axes[3].show_y_ticklabels);

        // Shared X bounds per column: col 0 = (0, 2), col 1 = (1, 3)
        assert_eq!(layout.axes[0].x_bounds, layout.axes[2].x_bounds);
        assert_eq!(layout.axes[1].x_bounds, layout.axes[3].x_bounds);
        // Col 0 raw [0, 8] -> 5% margin [-0.4, 8.4]
        assert!((layout.axes[0].x_bounds.0 - (-0.4)).abs() < 1e-9);
        assert!((layout.axes[0].x_bounds.1 - 8.4).abs() < 1e-9);

        // Shared Y bounds per row: row 0 = (0, 1), row 1 = (2, 3)
        assert_eq!(layout.axes[0].y_bounds, layout.axes[1].y_bounds);
        assert_eq!(layout.axes[2].y_bounds, layout.axes[3].y_bounds);
        // Row 0 raw [0, 20] -> 5% margin [-1.0, 21.0]
        assert!((layout.axes[0].y_bounds.0 - (-1.0)).abs() < 1e-9);
        assert!((layout.axes[0].y_bounds.1 - 21.0).abs() < 1e-9);

        // Spanning labels promoted, individual labels cleared on bottom row / left col
        assert_eq!(layout.span_labels.len(), 2);
        assert_eq!(layout.span_labels[0].text, "Time (s)");
        assert_eq!(layout.span_labels[1].text, "Value");
        assert!(layout.axes[2].xlabel.is_none());
        assert!(layout.axes[3].xlabel.is_none());
        assert!(layout.axes[0].ylabel.is_none());
        assert!(layout.axes[2].ylabel.is_none());

        // ABC labels
        let abcs: Vec<&str> = layout
            .axes
            .iter()
            .map(|a| a.abc_label.as_ref().unwrap().text.as_str())
            .collect();
        assert_eq!(abcs, vec!["(a)", "(b)", "(c)", "(d)"]);

        // Zero overlapping plot_boxes
        for i in 0..4 {
            for j in (i + 1)..4 {
                assert!(
                    !rects_overlap(layout.axes[i].plot_box, layout.axes[j].plot_box),
                    "plot_box {i} and {j} overlap"
                );
                assert!(
                    !rects_overlap(layout.axes[i].outer_box, layout.axes[j].outer_box),
                    "outer_box {i} and {j} overlap"
                );
            }
        }
    }

    #[test]
    fn abc_formatting_styles() {
        assert_eq!(solver::format_abc_label("a", 0), "a");
        assert_eq!(solver::format_abc_label("a", 2), "c");
        assert_eq!(solver::format_abc_label("A", 0), "A");
        assert_eq!(solver::format_abc_label("A", 1), "B");
        assert_eq!(solver::format_abc_label("(a)", 0), "(a)");
        assert_eq!(solver::format_abc_label("(a)", 3), "(d)");
        assert_eq!(solver::format_abc_label("a.", 0), "a.");
        assert_eq!(solver::format_abc_label("a.", 1), "b.");
    }

    #[test]
    fn rowspan_colspan_gridspec_no_overlap() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.grid.nrows = 2;
        fig.grid.ncols = 2;
        fig.grid.width_ratios = vec![1.0, 1.0];
        fig.grid.height_ratios = vec![1.0, 1.0];
        fig.axes = vec![
            AxesSpec::new(
                0,
                GridCell {
                    row: 0,
                    col: 0,
                    rowspan: 1,
                    colspan: 2,
                },
            ),
            AxesSpec::new(
                1,
                GridCell {
                    row: 1,
                    col: 0,
                    rowspan: 1,
                    colspan: 1,
                },
            ),
            AxesSpec::new(
                2,
                GridCell {
                    row: 1,
                    col: 1,
                    rowspan: 1,
                    colspan: 1,
                },
            ),
        ];
        fig.axes[0].config.title = Some("Full Width Top".to_string());
        fig.axes[1].config.title = Some("Bottom Left".to_string());
        fig.axes[2].config.title = Some("Bottom Right".to_string());

        let layout = solve_layout(&fig).expect("colspan layout should succeed");
        assert_eq!(layout.axes.len(), 3);
        let top = layout.axes[0].plot_box;
        let bl = layout.axes[1].plot_box;
        let br = layout.axes[2].plot_box;

        assert!((top.x - bl.x).abs() < 1e-6);
        assert!((top.right() - br.right()).abs() < 1e-6);
        assert!(top.width > bl.width + br.width);
        assert!(!rects_overlap(top, bl));
        assert!(!rects_overlap(top, br));
        assert!(!rects_overlap(bl, br));
    }

    #[test]
    fn outer_bottom_legend_and_right_spanning_colorbar() {
        let mut fig = FigureSpec::subplots(2, 2);
        for (idx, ax) in fig.axes.iter_mut().enumerate() {
            ax.config.title = Some(format!("Panel {idx}"));
            ax.config.xlabel = Some("X Axis".to_string());
            ax.config.ylabel = Some("Y Axis".to_string());
            ax.series.push(SeriesSpec::Image {
                data: vec![0.0, 1.0, 2.0, 3.0],
                nrows: 2,
                ncols: 2,
                extent: Some([0.0, 10.0, 0.0, 10.0]),
                colormap: "Fire".to_string(),
                vmin: Some(0.0),
                vmax: Some(3.0),
                origin_lower: true,
                interpolation: Interpolation::Nearest,
                alpha: 1.0,
                label: None,
                zorder: 0,
            });
        }

        // Right spanning colorbar across rows 0..=1 on col 1
        fig.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::GridSpan {
                row_start: 0,
                row_end: 1,
                col_start: 1,
                col_end: 1,
            },
            side: Side::Right,
            colormap: "Fire".to_string(),
            vmin: 0.0,
            vmax: 3.0,
            label: Some("Temperature (K)".to_string()),
            ticks: Some(vec![0.0, 1.0, 2.0, 3.0]),
            width_pt: None,
            pad_pt: None,
        });

        // Figure-level outer bottom multi-column legend
        fig.guides.push(GuideSpec::Legend {
            target: GuideTarget::Figure,
            loc: LegendLocation::OuterBottom,
            entries: vec![
                LegendEntry {
                    label: "Model A".to_string(),
                    color: Color::BLACK,
                    kind: LegendSwatchKind::Patch,
                },
                LegendEntry {
                    label: "Model B".to_string(),
                    color: Color::rgb(0.8, 0.2, 0.2),
                    kind: LegendSwatchKind::Patch,
                },
                LegendEntry {
                    label: "Obs".to_string(),
                    color: Color::rgb(0.2, 0.4, 0.8),
                    kind: LegendSwatchKind::Marker {
                        marker: MarkerShape::Circle,
                    },
                },
            ],
            title: Some("Datasets".to_string()),
            ncols: Some(3),
            frameon: Some(true),
            fontsize: None,
        });

        let layout = solve_layout(&fig).expect("spanning guides layout should succeed");
        let fig_rect = Rect::new(0.0, 0.0, layout.figure_width_pt, layout.figure_height_pt);

        assert_eq!(layout.colorbars.len(), 1);
        let cb = &layout.colorbars[0];
        assert!(!cb.horizontal);
        assert!(cb.bar_rect.x > layout.axes[1].plot_box.right());
        assert!((cb.bar_rect.y - layout.axes[1].plot_box.y).abs() < 1e-6);
        assert!((cb.bar_rect.bottom() - layout.axes[3].plot_box.bottom()).abs() < 1e-6);
        assert!(rect_contains(fig_rect, cb.bar_rect));

        assert_eq!(layout.legends.len(), 1);
        let leg = &layout.legends[0];
        assert!(rect_contains(fig_rect, leg.box_rect));
        assert!(leg.frameon);
        assert_eq!(leg.items.len(), 3);
        // 3 columns in 1 row -> all 3 items share the same y
        assert!((leg.items[0].label_y - leg.items[1].label_y).abs() < 1e-6);
        assert!((leg.items[1].label_y - leg.items[2].label_y).abs() < 1e-6);
        assert!(leg.items[0].swatch_rect.x < leg.items[1].swatch_rect.x);
        assert!(leg.items[1].swatch_rect.x < leg.items[2].swatch_rect.x);

        // Outer bottom legend must lie below the promoted span x label and all axes
        let span_x = layout
            .span_labels
            .iter()
            .find(|s| s.text == "X Axis")
            .unwrap();
        assert!(leg.box_rect.y > span_x.y);

        // Zero overlap between colorbar, legend, and all axes plot/outer boxes
        assert!(!rects_overlap(cb.bar_rect, leg.box_rect));
        for ax in &layout.axes {
            assert!(!rects_overlap(ax.plot_box, cb.bar_rect));
            assert!(!rects_overlap(ax.plot_box, leg.box_rect));
            assert!(!rects_overlap(ax.outer_box, cb.bar_rect));
            assert!(!rects_overlap(ax.outer_box, leg.box_rect));
            // Image tight 0% margin
            assert_eq!(ax.x_bounds, (0.0, 10.0));
            assert_eq!(ax.y_bounds, (0.0, 10.0));
        }
    }

    #[test]
    fn explicit_size_in_vs_auto_refwidth() {
        let mut fig_auto = FigureSpec::subplots(1, 2);
        fig_auto.grid.width_ratios = vec![2.0, 1.0];
        fig_auto.axes[0]
            .series
            .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
        fig_auto.axes[1]
            .series
            .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
        let l_auto = solve_layout(&fig_auto).unwrap();
        let ref_w = inches_to_pt(fig_auto.grid.ref_width_in);
        assert!((l_auto.axes[0].plot_box.width - 2.0 * ref_w).abs() < 1e-6);
        assert!((l_auto.axes[1].plot_box.width - 1.0 * ref_w).abs() < 1e-6);

        let mut fig_fixed = fig_auto;
        fig_fixed.size_in = Some((8.0, 4.0));
        let l_fixed = solve_layout(&fig_fixed).unwrap();
        assert!((l_fixed.figure_width_pt - 576.0).abs() < 1e-6);
        assert!((l_fixed.figure_height_pt - 288.0).abs() < 1e-6);
        assert!(
            (l_fixed.axes[0].plot_box.width / l_fixed.axes[1].plot_box.width - 2.0).abs() < 1e-6
        );
        assert!(!rects_overlap(
            l_fixed.axes[0].outer_box,
            l_fixed.axes[1].outer_box
        ));
    }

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
            colormap: "BuRd".into(),
            vmin: None,
            vmax: None,
            linewidth: 1.0,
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
            colormap: "BuRd".into(),
            vmin: None,
            vmax: None,
            linewidth: 1.0,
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
        fig_lim.axes[0].config.xticklabels =
            Some(vec!["low".into(), "mid".into(), "high".into()]);
        fig_lim.axes[0].config.title = Some("Aligned".into());
        fig_lim.axes[0].config.title_align = TextAlign::Left;
        fig_lim.axes[0].config.aspect = Some(1.0);
        let l_lim = solve_layout(&fig_lim).unwrap();
        assert_eq!(l_lim.axes[0].x_bounds, (2.0, 8.0));
        assert_eq!(l_lim.axes[0].y_bounds, (-1.0, 1.0));
        assert_eq!(l_lim.axes[0].x_ticks.major.len(), 3);
        assert_eq!(l_lim.axes[0].x_ticks.major[1].label, "mid");
        // aspect = 1.0 with x_span=6, y_span=2 -> box width / height = 3.0
        assert!(
            ((l_lim.axes[0].plot_box.width / l_lim.axes[0].plot_box.height) - 3.0).abs() < 1e-6
        );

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
            base: 10.0,
        };
        fig.axes[0]
            .series
            .push(line_series(vec![0.0, 1.0], vec![-100.0, 100.0], None));

        fig.axes[1].config.xscale = ScaleKind::Categorical(vec![
            "Spring".into(),
            "Summer".into(),
            "Autumn".into(),
        ]);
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
        });
        fig.guides.push(GuideSpec::Legend {
            target: GuideTarget::Figure,
            loc: LegendLocation::OuterRight,
            entries: vec![LegendEntry {
                label: "Series".into(),
                color: Color::BLACK,
                kind: LegendSwatchKind::Patch,
            }],
            title: None,
            ncols: None,
            frameon: None,
            fontsize: None,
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
        let (sw, sh) = megaplot_style::estimate_text_size(&sup.text, sup.font_size, true);
        assert!(sup.x - 0.5 * sw >= -1e-6);
        assert!(sup.x + 0.5 * sw <= ls.figure_width_pt + 1e-6);
        assert!(sup.y - 0.5 * sh >= 0.0);
    }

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
            projection: megaplot_core::GeoProjection::Robinson,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: None,
            land_color: None,
        };
        fig.axes[1].projection = AxesProjection::Geo {
            projection: megaplot_core::GeoProjection::Orthographic {
                center_lon: 0.0,
                center_lat: 20.0,
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: None,
            land_color: None,
        };
        fig.axes[2].projection = AxesProjection::Globe3D {
            camera: Camera3D::default(),
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::from_hex("#d8eaf6").unwrap(),
            land_color: Color::from_hex("#d5dec8").unwrap(),
        };

        let layout = solve_layout(&fig).unwrap();

        // Robinson natural aspect
        let (rxmin, rxmax, rymin, rymax) =
            megaplot_geo::projection_bounds(megaplot_core::GeoProjection::Robinson);
        let rob_ax = &layout.axes[0];
        assert!((rob_ax.x_bounds.0 - rxmin).abs() < 1e-9);
        assert!((rob_ax.x_bounds.1 - rxmax).abs() < 1e-9);
        assert!((rob_ax.y_bounds.0 - rymin).abs() < 1e-9);
        assert!((rob_ax.y_bounds.1 - rymax).abs() < 1e-9);
        let expected_rob_aspect = (rxmax - rxmin) / (rymax - rymin);
        assert!(
            ((rob_ax.plot_box.width / rob_ax.plot_box.height) - expected_rob_aspect).abs() < 1e-6
        );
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
        ax.panels.push(megaplot_core::PanelSpec {
            side: Side::Right,
            width_pt: 36.0,
            pad_pt: 4.4,
            axes: Box::new(right_ax),
        });

        let mut top_ax = AxesSpec::new(11, ax.cell);
        top_ax
            .series
            .push(line_series(vec![0.0, 10.0], vec![0.0, 8.0], None));
        ax.panels.push(megaplot_core::PanelSpec {
            side: Side::Top,
            width_pt: 36.0,
            pad_pt: 4.4,
            axes: Box::new(top_ax),
        });

        let layout = solve_layout(&fig).unwrap();
        let canvas = Rect::new(0.0, 0.0, layout.figure_width_pt, layout.figure_height_pt);
        let host = &layout.axes[0];
        assert_eq!(host.panels.len(), 2);

        let right_p = &host.panels[0];
        assert_eq!(right_p.side, Side::Right);
        assert!((right_p.axes.plot_box.y - host.plot_box.y).abs() < 1e-9);
        assert!((right_p.axes.plot_box.height - host.plot_box.height).abs() < 1e-9);
        assert!((right_p.axes.plot_box.x - (host.plot_box.right() + 4.4)).abs() < 1e-9);
        assert!((right_p.axes.plot_box.width - 36.0).abs() < 1e-9);
        assert!(!rects_overlap(host.plot_box, right_p.axes.plot_box));
        assert!(rect_contains(canvas, right_p.axes.plot_box));

        let top_p = &host.panels[1];
        assert_eq!(top_p.side, Side::Top);
        assert!((top_p.axes.plot_box.x - host.plot_box.x).abs() < 1e-9);
        assert!((top_p.axes.plot_box.width - host.plot_box.width).abs() < 1e-9);
        assert!((top_p.axes.plot_box.bottom() - (host.plot_box.y - 4.4)).abs() < 1e-9);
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
        ax.panels.push(megaplot_core::PanelSpec {
            side: Side::Right,
            width_pt: 36.0,
            pad_pt: 4.4,
            axes: Box::new(right_ax),
        });

        let mut top_ax = AxesSpec::new(11, ax.cell);
        top_ax.config.ylim = Some((0.0, 500.0));
        top_ax
            .series
            .push(line_series(vec![0.0, 10.0], vec![0.0, 500.0], None));
        ax.panels.push(megaplot_core::PanelSpec {
            side: Side::Top,
            width_pt: 36.0,
            pad_pt: 4.4,
            axes: Box::new(top_ax),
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
        fig.axes[0].config.color_norm = megaplot_core::ColorNorm::Log;
        fig.axes[0].series.push(SeriesSpec::HexBin {
            x: vec![1.0, 2.0, 5.0],
            y: vec![-2.0, 0.0, 4.0],
            gridsize: 10,
            colormap: "Fire".to_string(),
            vmin: Some(1.0),
            vmax: Some(100.0),
            norm: megaplot_core::ColorNorm::Log,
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
        });
        fig.axes[3].patches.push(megaplot_core::PatchSpec::Circle {
            cx: 4.0,
            cy: 3.0,
            radius: 1.0,
            facecolor: Color::BLACK,
            edgecolor: None,
            edgewidth: 0.6,
            alpha: 0.5,
        });
        fig.axes[3].patches.push(megaplot_core::PatchSpec::HLine {
            y: 0.0,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::BLACK,
            linewidth: 0.8,
            linestyle: LineStyle::Dashed,
            alpha: 1.0,
            label: None,
        });

        let layout = solve_layout(&fig).unwrap();

        // HexBin bounds + Log ColorNorm propagated to ColorbarLayout
        assert!(layout.axes[0].x_bounds.0 < 1.0 && layout.axes[0].x_bounds.1 > 5.0);
        assert!(layout.axes[0].y_bounds.0 < -2.0 && layout.axes[0].y_bounds.1 > 4.0);
        assert_eq!(layout.colorbars.len(), 1);
        assert_eq!(layout.colorbars[0].norm, megaplot_core::ColorNorm::Log);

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
        fig_hline.axes[0].patches.push(megaplot_core::PatchSpec::HLine {
            y: 5.0,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::BLACK,
            linewidth: 1.0,
            linestyle: LineStyle::Solid,
            alpha: 1.0,
            label: None,
        });
        let lh = solve_layout(&fig_hline).unwrap();
        assert_eq!(lh.axes[0].x_bounds, (0.0, 1.0));
        assert_eq!(lh.axes[0].y_bounds, (0.0, 1.0));
    }
}
