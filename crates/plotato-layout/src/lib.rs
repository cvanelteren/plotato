//! Deterministic, renderer-independent figure layout engine for Plotato.

pub mod bounds;
pub mod guides;
pub mod lint;
pub mod solver;
pub mod types;

pub use lint::{
    CheckFinding, CheckOptions, CheckReport, CheckSeverity, DEFAULT_MIN_CONTRAST,
    DEFAULT_MIN_CVD_DELTA_E, DEFAULT_MIN_FONT_PT, LintError, check_figure, check_figure_with,
};
pub use types::*;

use plotato_core::{FigureSpec, TextMode};
use std::cell::Cell;
use thiserror::Error;

thread_local! {
    static ACTIVE_LAYOUT_TEXT_MODE: Cell<TextMode> = const { Cell::new(TextMode::MathText) };
}

pub(crate) struct ActiveLayoutTextModeGuard {
    prev: TextMode,
}

impl ActiveLayoutTextModeGuard {
    pub(crate) fn set(mode: TextMode) -> Self {
        let prev = ACTIVE_LAYOUT_TEXT_MODE.with(|cell| cell.replace(mode));
        Self { prev }
    }
}

impl Drop for ActiveLayoutTextModeGuard {
    fn drop(&mut self) {
        ACTIVE_LAYOUT_TEXT_MODE.with(|cell| cell.set(self.prev));
    }
}

#[inline]
pub(crate) fn active_layout_text_mode() -> TextMode {
    ACTIVE_LAYOUT_TEXT_MODE.with(Cell::get)
}

/// Measure text `(width_pt, height_pt)` respecting the active [`TextMode`].
#[inline]
pub fn measure_text_for_mode(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    font_family: &str,
    mode: TextMode,
) -> (f64, f64) {
    match mode {
        TextMode::MathText => {
            plotato_style::estimate_text_size_for_family(text, font_size_pt, bold, font_family)
        }
        TextMode::Typst => plotato_style::measure_typst_text_size_for_family_styled(
            text,
            font_size_pt,
            bold,
            false,
            plotato_style::DEFAULT_LINESPACING,
            font_family,
        ),
        TextMode::Plain => plotato_style::measure_plain_text_size_for_family_styled(
            text,
            font_size_pt,
            bold,
            false,
            plotato_style::DEFAULT_LINESPACING,
            font_family,
        ),
    }
}

#[derive(Debug, Error)]
pub enum LayoutError {
    #[error("invalid grid configuration: {0}")]
    InvalidGrid(String),
    #[error("axes cell out of bounds: {0}")]
    CellOutOfBounds(String),
}

/// Deterministically solve figure geometry, data bounds, shared ticks, outer colorbars & legends.
pub fn solve_layout(spec: &FigureSpec) -> Result<LayoutResult, LayoutError> {
    solve_layout_with_text_mode(spec, spec.text_mode)
}

/// Deterministically solve figure layout using an explicit [`TextMode`] override for text metrics.
pub fn solve_layout_with_text_mode(
    spec: &FigureSpec,
    mode: TextMode,
) -> Result<LayoutResult, LayoutError> {
    let _mode_guard = ActiveLayoutTextModeGuard::set(mode);
    solver::solve(spec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::{
        AbcConfig, AbcLocation, AxesProjection, AxesSpec, BoxGroupData, Camera3D, ColorbarExtend,
        FigureSpec, GridCell, GuideSpec, GuideTarget, InsetSpec, Interpolation, LegendEntry,
        LegendLocation, LegendSwatchKind, PanelSpec, ScaleKind, SecondaryAxisSpec, SeriesSpec,
        ShareMode, Side, StepMode, ViolinGroupData,
    };
    use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, TextAlign, inches_to_pt};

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
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        }
    }

    #[test]
    fn single_1x1_with_labels_colorbar_and_inner_legend() {
        let mut fig = FigureSpec::subplots(1, 1);
        let ax = &mut fig.axes[0];
        ax.config.title = Some("Signal Response".to_string());
        ax.config.xlabel = Some("Time (s)".to_string());
        ax.config.ylabel = Some("Amplitude (V)".to_string());
        ax.series.push(line_series(
            vec![0.0, 10.0],
            vec![0.0, 20.0],
            Some("Channel A"),
        ));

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
                markersize: None,
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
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
            bbox_to_anchor: None,
            bbox_to_anchor_size: None,
        });

        let layout = solve_layout(&fig).expect("1x1 layout should succeed");
        assert_eq!(layout.axes.len(), 1);
        let ax_l = &layout.axes[0];

        // Auto refwidth = 2.7 in = 194.4 pt, aspect = 4/3 -> height = 145.8 pt
        assert!((ax_l.plot_box.width - 194.4).abs() < 1e-6);
        assert!((ax_l.plot_box.height - 194.4).abs() < 1e-6);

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

        // Figure-level outer bottom multi-column legend
        fig.guides.push(GuideSpec::Legend {
            target: GuideTarget::Figure,
            loc: LegendLocation::OuterBottom,
            entries: vec![
                LegendEntry {
                    label: "Model A".to_string(),
                    color: Color::BLACK,
                    kind: LegendSwatchKind::Patch,
                    markersize: None,
                    edgecolor: None,
                    hatch: None,
                    markerfacecolor: None,
                    markeredgewidth: None,
                },
                LegendEntry {
                    label: "Model B".to_string(),
                    color: Color::rgb(0.8, 0.2, 0.2),
                    kind: LegendSwatchKind::Patch,
                    markersize: None,
                    edgecolor: None,
                    hatch: None,
                    markerfacecolor: None,
                    markeredgewidth: None,
                },
                LegendEntry {
                    label: "Obs".to_string(),
                    color: Color::rgb(0.2, 0.4, 0.8),
                    kind: LegendSwatchKind::Marker {
                        marker: MarkerShape::Circle,
                    },
                    markersize: None,
                    edgecolor: None,
                    hatch: None,
                    markerfacecolor: None,
                    markeredgewidth: None,
                },
            ],
            title: Some("Datasets".to_string()),
            ncols: Some(3),
            frameon: Some(true),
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
            bbox_to_anchor: None,
            bbox_to_anchor_size: None,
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
            markersize: None,
            edgecolor: None,
            hatch: None,
            markerfacecolor: None,
            markeredgewidth: None,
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
                bbox_to_anchor: None,
                bbox_to_anchor_size: None,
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
            bbox_to_anchor: None,
            bbox_to_anchor_size: None,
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
                    },
                ]),
                markersize: None,
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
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

    fn make_outer_legend(target: GuideTarget, loc: LegendLocation, labels: &[&str]) -> GuideSpec {
        GuideSpec::Legend {
            target,
            loc,
            entries: labels
                .iter()
                .map(|lbl| LegendEntry {
                    label: (*lbl).to_string(),
                    color: Color::rgb(0.2, 0.4, 0.8),
                    kind: LegendSwatchKind::Patch,
                    markersize: None,
                    edgecolor: None,
                    hatch: None,
                    markerfacecolor: None,
                    markeredgewidth: None,
                })
                .collect(),
            title: Some("Legend".to_string()),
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
            align: plotato_core::GuideAlign::Center,
            fancybox: None,
            shadow: false,
            columnspacing_pt: None,
            pad_pt: None,
            bbox_to_anchor: None,
            bbox_to_anchor_size: None,
        }
    }

    fn assert_layout_strictly_inside_canvas(layout: &LayoutResult) {
        let fw = layout.figure_width_pt;
        let fh = layout.figure_height_pt;
        assert!(fw.is_finite() && fw > 0.0, "invalid figure_width_pt={fw}");
        assert!(fh.is_finite() && fh > 0.0, "invalid figure_height_pt={fh}");
        let fig_rect = Rect::new(0.0, 0.0, fw, fh);

        for ax in &layout.axes {
            let pb = ax.plot_box;
            assert!(
                pb.x.is_finite()
                    && pb.y.is_finite()
                    && pb.width.is_finite()
                    && pb.height.is_finite(),
                "non-finite plot_box for axes {}: {pb:?}",
                ax.axes_id
            );
            assert!(
                pb.width > 0.0 && pb.height > 0.0,
                "non-positive plot_box for axes {}: {pb:?}",
                ax.axes_id
            );
            assert!(
                pb.x >= -1e-9
                    && pb.y >= -1e-9
                    && pb.right() <= fw + 1e-9
                    && pb.bottom() <= fh + 1e-9,
                "plot_box overflows canvas [0, {fw}] x [0, {fh}] for axes {}: {pb:?}",
                ax.axes_id
            );
            assert!(
                rect_contains(fig_rect, ax.outer_box),
                "outer_box overflows canvas [0, {fw}] x [0, {fh}] for axes {}: {:?}",
                ax.axes_id,
                ax.outer_box
            );
        }

        if let Some(st) = &layout.suptitle {
            assert!(
                st.x.is_finite() && st.y.is_finite(),
                "non-finite suptitle: {st:?}"
            );
            assert!(
                st.x >= 0.0 && st.x <= fw && st.y >= 0.0 && st.y <= fh,
                "suptitle outside canvas [0, {fw}] x [0, {fh}]: ({}, {})",
                st.x,
                st.y
            );
        }

        for sl in &layout.span_labels {
            assert!(
                sl.x.is_finite() && sl.y.is_finite(),
                "non-finite span_label {}: {sl:?}",
                sl.text
            );
            assert!(
                sl.x >= 0.0 && sl.x <= fw && sl.y >= 0.0 && sl.y <= fh,
                "span_label '{}' outside canvas [0, {fw}] x [0, {fh}]: ({}, {})",
                sl.text,
                sl.x,
                sl.y
            );
        }

        for (i, cb) in layout.colorbars.iter().enumerate() {
            let br = cb.bar_rect;
            assert!(
                br.x.is_finite()
                    && br.y.is_finite()
                    && br.width.is_finite()
                    && br.height.is_finite(),
                "non-finite colorbar {i} bar_rect: {br:?}"
            );
            assert!(
                br.width > 0.0 && br.height > 0.0,
                "non-positive colorbar {i} bar_rect: {br:?}"
            );
            assert!(
                rect_contains(fig_rect, br),
                "colorbar {i} bar_rect overflows canvas [0, {fw}] x [0, {fh}]: {br:?}"
            );
            if let Some(lbl) = &cb.label {
                assert!(
                    lbl.x.is_finite() && lbl.y.is_finite(),
                    "non-finite colorbar {i} label: {lbl:?}"
                );
                assert!(
                    lbl.x >= 0.0 && lbl.x <= fw && lbl.y >= 0.0 && lbl.y <= fh,
                    "colorbar {i} label outside canvas [0, {fw}] x [0, {fh}]: ({}, {})",
                    lbl.x,
                    lbl.y
                );
            }
        }

        for (i, leg) in layout.legends.iter().enumerate() {
            let lr = leg.box_rect;
            assert!(
                lr.x.is_finite()
                    && lr.y.is_finite()
                    && lr.width.is_finite()
                    && lr.height.is_finite(),
                "non-finite legend {i} box_rect: {lr:?}"
            );
            assert!(
                lr.width > 0.0 && lr.height > 0.0,
                "non-positive legend {i} box_rect: {lr:?}"
            );
            assert!(
                rect_contains(fig_rect, lr),
                "legend {i} box_rect overflows canvas [0, {fw}] x [0, {fh}]: {lr:?}"
            );
        }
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
        assert!(
            (layout.axes[2].plot_box.height / layout.axes[0].plot_box.height - 1.5).abs() < 1e-6
        );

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

        let expected_grid =
            compute_wcs_grid(&base_wcs, (0.0, 100.0), (0.0, 100.0), false, false, 5);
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
                .all(|&v| v >= 2.0 - 1e-9 && v <= 8.0 + 1e-9)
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
                .all(|&v| v >= 0.0 - 1e-9 && v <= 10.0 + 1e-9)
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

    fn text_bbox(t: &PositionedText) -> Rect {
        let (tw, th) = plotato_style::measure_text_size_for_family(
            &t.text,
            t.font_size,
            t.weight == plotato_style::FontWeight::Bold,
            "",
        );
        let theta = t.rotation_deg.to_radians().abs();
        let proj_w = tw * theta.cos() + th * theta.sin();
        let proj_h = tw * theta.sin() + th * theta.cos();
        let x0 = match t.align {
            TextAlign::Left => t.x,
            TextAlign::Center => t.x - 0.5 * proj_w,
            TextAlign::Right => t.x - proj_w,
        };
        let y0 = t.y - 0.5 * proj_h;
        Rect::new(x0, y0, proj_w, proj_h)
    }

    fn union_rect(a: Rect, b: Rect) -> Rect {
        let x0 = a.x.min(b.x);
        let y0 = a.y.min(b.y);
        let x1 = a.right().max(b.right());
        let y1 = a.bottom().max(b.bottom());
        Rect::new(x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0))
    }

    fn collect_axes_and_inset_chrome_bboxes(
        al: &AxesLayout,
        theme: &plotato_style::Theme,
        out: &mut Vec<(String, Rect)>,
    ) {
        let pb = al.plot_box;
        out.push((format!("ax{}.plot_box", al.axes_id), pb));
        if let Some(t) = &al.title {
            out.push((format!("ax{}.title({})", al.axes_id, t.text), text_bbox(t)));
        }
        for et in &al.extra_titles {
            out.push((
                format!("ax{}.extra_title({})", al.axes_id, et.text),
                text_bbox(et),
            ));
        }
        if let Some(abc) = &al.abc_label {
            out.push((
                format!("ax{}.abc({})", al.axes_id, abc.text),
                text_bbox(abc),
            ));
        }
        if let Some(xl) = &al.xlabel {
            out.push((
                format!("ax{}.xlabel({})", al.axes_id, xl.text),
                text_bbox(xl),
            ));
        }
        if let Some(yl) = &al.ylabel {
            out.push((
                format!("ax{}.ylabel({})", al.axes_id, yl.text),
                text_bbox(yl),
            ));
        }

        let dir_x = al.tick_dir_x.unwrap_or(theme.tick_direction);
        let dir_y = al.tick_dir_y.unwrap_or(theme.tick_direction);
        let len_x = al.xtick_len_pt.unwrap_or(theme.tick_major_size);
        let len_y = al.ytick_len_pt.unwrap_or(theme.tick_major_size);
        let out_x = match dir_x {
            plotato_style::TickDirection::Out | plotato_style::TickDirection::InOut => len_x,
            plotato_style::TickDirection::In => 0.0,
        };
        let out_y = match dir_y {
            plotato_style::TickDirection::Out | plotato_style::TickDirection::InOut => len_y,
            plotato_style::TickDirection::In => 0.0,
        };
        let fs_x = al.tick_label_size_x.unwrap_or(theme.tick_label_size);
        let fs_y = al.tick_label_size_y.unwrap_or(theme.tick_label_size);

        if al.show_x_ticklabels {
            let x_span = (al.x_bounds.1 - al.x_bounds.0).abs().max(1e-12);
            let x_on_top = al.x_tick_loc == Some(Side::Top);
            for t in &al.x_ticks.major {
                if t.label.is_empty() {
                    continue;
                }
                let frac = (t.value - al.x_bounds.0) / x_span;
                let px = pb.x + frac * pb.width;
                if px < pb.x - 0.5 || px > pb.right() + 0.5 {
                    continue;
                }
                let (tw, th) = plotato_style::measure_text_size_for_family(
                    &t.label,
                    fs_x,
                    false,
                    theme.primary_font_family(),
                );
                let y0 = if x_on_top {
                    pb.y - out_x - theme.tick_major_pad - th
                } else {
                    pb.bottom() + out_x + theme.tick_major_pad
                };
                out.push((
                    format!("ax{}.xtick({})", al.axes_id, t.label),
                    Rect::new(px - 0.5 * tw, y0, tw, th),
                ));
            }
        }
        if al.show_y_ticklabels {
            let y_span = (al.y_bounds.1 - al.y_bounds.0).abs().max(1e-12);
            let y_on_right = al.y_tick_loc == Some(Side::Right);
            for t in &al.y_ticks.major {
                if t.label.is_empty() {
                    continue;
                }
                let frac = (t.value - al.y_bounds.0) / y_span;
                let py = pb.y + (1.0 - frac) * pb.height;
                if py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                    continue;
                }
                let (tw, th) = plotato_style::measure_text_size_for_family(
                    &t.label,
                    fs_y,
                    false,
                    theme.primary_font_family(),
                );
                let x0 = if y_on_right {
                    pb.right() + out_y + theme.tick_major_pad
                } else {
                    pb.x - out_y - theme.tick_major_pad - tw
                };
                out.push((
                    format!("ax{}.ytick({})", al.axes_id, t.label),
                    Rect::new(x0, py - 0.5 * th, tw, th),
                ));
            }
        }

        for ins in &al.insets {
            collect_axes_and_inset_chrome_bboxes(&ins.axes, theme, out);
        }
    }

    fn assert_all_axes_and_insets_strictly_inside_page(layout: &LayoutResult) {
        let canvas = Rect::new(0.0, 0.0, layout.figure_width_pt, layout.figure_height_pt);
        for ax in &layout.axes {
            let mut boxes = Vec::new();
            collect_axes_and_inset_chrome_bboxes(ax, &layout.theme, &mut boxes);
            for (tag, r) in boxes {
                assert!(
                    rect_contains(canvas, r),
                    "{tag} rect {r:?} overflows page canvas [0, {:.2}] x [0, {:.2}]",
                    layout.figure_width_pt,
                    layout.figure_height_pt
                );
            }
        }
    }

    fn make_hidden_host_spec(ax: &mut AxesSpec, title: Option<&str>) {
        ax.config.spines = Some(plotato_style::SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        });
        ax.config.xticks = Some(Vec::new());
        ax.config.yticks = Some(Vec::new());
        ax.config.grid_x = Some(false);
        ax.config.grid_y = Some(false);
        ax.config.title = title.map(ToOwned::to_owned);
    }

    fn make_inset(id: usize, cell: GridCell, bounds_frac: [f64; 4], ax: AxesSpec) -> InsetSpec {
        let mut ax = ax;
        ax.id = id;
        ax.cell = cell;
        InsetSpec {
            bounds_frac,
            indicate_zoom: false,
            indicator_color: Color::BLACK,
            indicator_linewidth: None,
            indicator_facecolor: None,
            indicator_dashed: false,
            axes: Box::new(ax),
        }
    }

    #[test]
    fn hidden_host_broken_x_edge_insets_stay_inside_page_at_large_and_compact_sizes() {
        for (w_in, h_in) in [(7.6, 3.6), (4.0, 2.0)] {
            let mut fig = FigureSpec::subplots(1, 1);
            fig.size_in = Some((w_in, h_in));
            let cell = fig.axes[0].cell;
            make_hidden_host_spec(&mut fig.axes[0], Some("Embedded Broken X-Axis"));

            let mut left_ax = AxesSpec::new(10, cell);
            left_ax.config.xlim = Some((0.0, 10.0));
            left_ax.config.ylim = Some((0.0, 100.0));
            left_ax.config.xlabel = Some("Time (s)".to_string());
            left_ax.config.xlabel_pos = Some(0.5 / 0.475);
            left_ax.config.ylabel = Some("Amplitude (mV)".to_string());
            left_ax.series.push(line_series(
                vec![0.0, 5.0, 10.0],
                vec![5.0, 45.0, 80.0],
                None,
            ));

            let mut right_ax = AxesSpec::new(11, cell);
            right_ax.config.xlim = Some((90.0, 100.0));
            right_ax.config.ylim = Some((0.0, 100.0));
            right_ax.config.yticks = Some(Vec::new());
            right_ax.series.push(line_series(
                vec![90.0, 95.0, 100.0],
                vec![82.0, 91.0, 98.0],
                None,
            ));

            fig.axes[0]
                .insets
                .push(make_inset(10, cell, [0.0, 0.0, 0.475, 1.0], left_ax));
            fig.axes[0]
                .insets
                .push(make_inset(11, cell, [0.525, 0.0, 0.475, 1.0], right_ax));

            let layout = solve_layout(&fig).unwrap();
            let host = &layout.axes[0];
            assert!(
                host.plot_box.x > 25.0,
                "expected non-zero left gutter for inset ticks/ylabel at {w_in}x{h_in}, got plot_box.x={}",
                host.plot_box.x
            );
            assert!(
                layout.figure_height_pt - host.plot_box.bottom() > 20.0,
                "expected non-zero bottom gutter for inset ticks/xlabel at {w_in}x{h_in}, got bottom gap={}",
                layout.figure_height_pt - host.plot_box.bottom()
            );
            assert_all_axes_and_insets_strictly_inside_page(&layout);
        }
    }

    #[test]
    fn hidden_host_broken_2x2_and_y_stacked_edge_insets_stay_inside_page() {
        // 1. 2x2 broken (both X and Y)
        let mut fig_2x2 = FigureSpec::subplots(1, 1);
        fig_2x2.size_in = Some((6.0, 4.0));
        let cell = fig_2x2.axes[0].cell;
        make_hidden_host_spec(&mut fig_2x2.axes[0], Some("2x2 Broken Axis"));

        let mut tl = AxesSpec::new(20, cell);
        tl.config.xlim = Some((0.0, 10.0));
        tl.config.ylim = Some((900.0, 1000.0));
        tl.config.xticks = Some(Vec::new());
        tl.config.ylabel = Some("Signal (a.u.)".to_string());
        tl.config.ylabel_pos = Some(0.5 - 0.525 / 0.475 * 0.5);
        tl.series
            .push(line_series(vec![0.0, 10.0], vec![910.0, 990.0], None));

        let mut tr = AxesSpec::new(21, cell);
        tr.config.xlim = Some((90.0, 100.0));
        tr.config.ylim = Some((900.0, 1000.0));
        tr.config.xticks = Some(Vec::new());
        tr.config.yticks = Some(Vec::new());
        tr.series
            .push(line_series(vec![90.0, 100.0], vec![920.0, 995.0], None));

        let mut bl = AxesSpec::new(22, cell);
        bl.config.xlim = Some((0.0, 10.0));
        bl.config.ylim = Some((0.0, 10.0));
        bl.config.xlabel = Some("Index (k)".to_string());
        bl.config.xlabel_pos = Some(0.5 / 0.475);
        bl.series
            .push(line_series(vec![0.0, 10.0], vec![1.0, 8.0], None));

        let mut br = AxesSpec::new(23, cell);
        br.config.xlim = Some((90.0, 100.0));
        br.config.ylim = Some((0.0, 10.0));
        br.config.yticks = Some(Vec::new());
        br.series
            .push(line_series(vec![90.0, 100.0], vec![2.0, 9.0], None));

        fig_2x2.axes[0]
            .insets
            .push(make_inset(20, cell, [0.0, 0.525, 0.475, 0.475], tl));
        fig_2x2.axes[0]
            .insets
            .push(make_inset(21, cell, [0.525, 0.525, 0.475, 0.475], tr));
        fig_2x2.axes[0]
            .insets
            .push(make_inset(22, cell, [0.0, 0.0, 0.475, 0.475], bl));
        fig_2x2.axes[0]
            .insets
            .push(make_inset(23, cell, [0.525, 0.0, 0.475, 0.475], br));

        let layout_2x2 = solve_layout(&fig_2x2).unwrap();
        assert_all_axes_and_insets_strictly_inside_page(&layout_2x2);

        // 2. Y-only stacked broken insets (including top inset title + compact size)
        let mut fig_y = FigureSpec::subplots(1, 1);
        fig_y.size_in = Some((4.2, 3.0));
        let cell_y = fig_y.axes[0].cell;
        make_hidden_host_spec(&mut fig_y.axes[0], Some("Stacked Broken Y-Axis"));

        let mut top_ax = AxesSpec::new(30, cell_y);
        top_ax.config.xlim = Some((0.0, 50.0));
        top_ax.config.ylim = Some((500.0, 1000.0));
        top_ax.config.xticks = Some(Vec::new());
        top_ax.config.title = Some("Upper Regime".to_string());
        top_ax.config.ylabel = Some("Counts".to_string());
        top_ax
            .series
            .push(line_series(vec![0.0, 50.0], vec![550.0, 950.0], None));

        let mut bot_ax = AxesSpec::new(31, cell_y);
        bot_ax.config.xlim = Some((0.0, 50.0));
        bot_ax.config.ylim = Some((0.0, 20.0));
        bot_ax.config.xlabel = Some("Frequency (Hz)".to_string());
        bot_ax
            .series
            .push(line_series(vec![0.0, 50.0], vec![1.0, 18.0], None));

        fig_y.axes[0]
            .insets
            .push(make_inset(30, cell_y, [0.0, 0.53, 1.0, 0.47], top_ax));
        fig_y.axes[0]
            .insets
            .push(make_inset(31, cell_y, [0.0, 0.0, 1.0, 0.47], bot_ax));

        let layout_y = solve_layout(&fig_y).unwrap();
        assert_all_axes_and_insets_strictly_inside_page(&layout_y);
        // Host title must sit cleanly above the top inset's own title
        let host_title = layout_y.axes[0].title.as_ref().expect("host title");
        let top_inset_title = layout_y.axes[0].insets[0]
            .axes
            .title
            .as_ref()
            .expect("top inset title");
        assert!(
            text_bbox(host_title).bottom() <= text_bbox(top_inset_title).y + 1e-6,
            "host title {:?} collided with top inset title {:?}",
            text_bbox(host_title),
            text_bbox(top_inset_title)
        );
    }

    #[test]
    fn broken_inset_host_in_1x2_grid_does_not_overlap_sibling_axes() {
        let mut fig = FigureSpec::subplots(1, 2);
        fig.size_in = Some((8.0, 3.2));
        fig.grid.share_x = ShareMode::None;
        fig.grid.share_y = ShareMode::None;

        // Axes 0: hidden host with broken-x edge insets
        let cell0 = fig.axes[0].cell;
        make_hidden_host_spec(&mut fig.axes[0], Some("Broken Left Panel"));

        let mut left_ax = AxesSpec::new(100, cell0);
        left_ax.config.xlim = Some((0.0, 10.0));
        left_ax.config.ylim = Some((0.0, 50.0));
        left_ax.config.xlabel = Some("Delay (ms)".to_string());
        left_ax.config.xlabel_pos = Some(0.5 / 0.475);
        left_ax.config.ylabel = Some("Voltage (mV)".to_string());
        left_ax
            .series
            .push(line_series(vec![0.0, 10.0], vec![2.0, 48.0], None));

        let mut right_ax = AxesSpec::new(101, cell0);
        right_ax.config.xlim = Some((900.0, 1000.0));
        right_ax.config.ylim = Some((0.0, 50.0));
        right_ax.config.yticks = Some(Vec::new());
        right_ax
            .series
            .push(line_series(vec![900.0, 1000.0], vec![45.0, 10.0], None));

        fig.axes[0]
            .insets
            .push(make_inset(100, cell0, [0.0, 0.0, 0.475, 1.0], left_ax));
        fig.axes[0]
            .insets
            .push(make_inset(101, cell0, [0.525, 0.0, 0.475, 1.0], right_ax));

        // Axes 1: standard Cartesian sibling plot with its own ticks & ylabel
        fig.axes[1].config.title = Some("Sibling Panel".to_string());
        fig.axes[1].config.xlabel = Some("Epoch".to_string());
        fig.axes[1].config.ylabel = Some("Loss (nats)".to_string());
        fig.axes[1].config.xlim = Some((0.0, 20.0));
        fig.axes[1].config.ylim = Some((0.0, 5.0));
        fig.axes[1]
            .series
            .push(line_series(vec![0.0, 20.0], vec![4.5, 0.2], None));

        let layout = solve_layout(&fig).unwrap();
        assert_all_axes_and_insets_strictly_inside_page(&layout);
        assert!(
            !rects_overlap(layout.axes[0].outer_box, layout.axes[1].outer_box),
            "axes 0 outer_box {:?} overlapped axes 1 outer_box {:?}",
            layout.axes[0].outer_box,
            layout.axes[1].outer_box
        );

        let mut boxes0 = Vec::new();
        collect_axes_and_inset_chrome_bboxes(&layout.axes[0], &layout.theme, &mut boxes0);
        let union0 = boxes0
            .iter()
            .map(|(_, r)| *r)
            .reduce(union_rect)
            .expect("axes 0 chrome");
        let mut boxes1 = Vec::new();
        collect_axes_and_inset_chrome_bboxes(&layout.axes[1], &layout.theme, &mut boxes1);
        let union1 = boxes1
            .iter()
            .map(|(_, r)| *r)
            .reduce(union_rect)
            .expect("axes 1 chrome");

        assert!(
            !rects_overlap(union0, layout.axes[1].outer_box),
            "axes 0 inset chrome bbox {union0:?} overlapped axes 1 outer_box {:?}",
            layout.axes[1].outer_box
        );
        assert!(
            !rects_overlap(union0, union1),
            "axes 0 inset chrome bbox {union0:?} overlapped axes 1 chrome bbox {union1:?}"
        );
    }

    #[test]
    fn interior_zoom_inset_does_not_change_host_plot_box() {
        let mut fig_base = FigureSpec::subplots(1, 1);
        fig_base.size_in = Some((6.0, 4.0));
        fig_base.axes[0].config.xlim = Some((0.0, 10.0));
        fig_base.axes[0].config.ylim = Some((0.0, 100.0));
        fig_base.axes[0].config.xlabel = Some("X".to_string());
        fig_base.axes[0].config.ylabel = Some("Y".to_string());
        fig_base.axes[0].config.title = Some("Zoom Inset Invariance".to_string());
        fig_base.axes[0]
            .series
            .push(line_series(vec![0.0, 10.0], vec![0.0, 100.0], None));

        let mut fig_with_zoom = fig_base.clone();
        let cell = fig_with_zoom.axes[0].cell;
        let mut zoom_ax = AxesSpec::new(77, cell);
        zoom_ax.config.xlim = Some((2.0, 4.0));
        zoom_ax.config.ylim = Some((20.0, 40.0));
        zoom_ax
            .series
            .push(line_series(vec![2.0, 4.0], vec![20.0, 40.0], None));
        fig_with_zoom.axes[0].insets.push(InsetSpec {
            bounds_frac: [0.55, 0.55, 0.35, 0.35],
            indicate_zoom: true,
            indicator_color: Color::BLACK,
            indicator_linewidth: None,
            indicator_facecolor: None,
            indicator_dashed: false,
            axes: Box::new(zoom_ax),
        });

        let layout_base = solve_layout(&fig_base).unwrap();
        let layout_zoom = solve_layout(&fig_with_zoom).unwrap();
        let pb0 = layout_base.axes[0].plot_box;
        let pb1 = layout_zoom.axes[0].plot_box;
        assert!(
            (pb0.x - pb1.x).abs() < 1e-9
                && (pb0.y - pb1.y).abs() < 1e-9
                && (pb0.width - pb1.width).abs() < 1e-9
                && (pb0.height - pb1.height).abs() < 1e-9,
            "interior zoom inset unexpectedly altered host plot_box: base={pb0:?} vs zoom={pb1:?}"
        );
    }

    #[test]
    fn nested_edge_touching_insets_reserve_overhang_recursively() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.size_in = Some((5.0, 3.0));
        let cell = fig.axes[0].cell;
        make_hidden_host_spec(&mut fig.axes[0], Some("Nested Edge Inset"));

        let mut outer_inset_ax = AxesSpec::new(200, cell);
        make_hidden_host_spec(&mut outer_inset_ax, None);

        let mut inner_inset_ax = AxesSpec::new(201, cell);
        inner_inset_ax.config.xlim = Some((0.0, 100.0));
        inner_inset_ax.config.ylim = Some((0.0, 1000.0));
        inner_inset_ax.config.xlabel = Some("Nested X".to_string());
        inner_inset_ax.config.ylabel = Some("Nested Y".to_string());
        inner_inset_ax
            .series
            .push(line_series(vec![0.0, 100.0], vec![0.0, 1000.0], None));

        outer_inset_ax
            .insets
            .push(make_inset(201, cell, [0.0, 0.0, 1.0, 1.0], inner_inset_ax));
        fig.axes[0]
            .insets
            .push(make_inset(200, cell, [0.0, 0.0, 0.5, 1.0], outer_inset_ax));

        let layout = solve_layout(&fig).unwrap();
        assert_all_axes_and_insets_strictly_inside_page(&layout);
    }

    #[test]
    fn empty_custom_tick_labels_hide_all_major_labels() {
        let mut fig = FigureSpec::subplots(1, 2);
        fig.add_line(
            0,
            vec![0.0, 1.0, 2.0, 3.0],
            vec![0.0, 10.0, 20.0, 30.0],
            None,
        )
        .unwrap();
        fig.axes[0].config.xticklabels = Some(vec![]);
        fig.axes[0].config.yticklabels = Some(vec![]);

        // Also test with explicit custom xticks/yticks
        fig.add_line(1, vec![0.0, 1.0, 2.0], vec![0.0, 5.0, 10.0], None)
            .unwrap();
        fig.axes[1].config.xticks = Some(vec![0.0, 1.0, 2.0]);
        fig.axes[1].config.xticklabels = Some(vec![]);
        fig.axes[1].config.yticks = Some(vec![0.0, 5.0, 10.0]);
        fig.axes[1].config.yticklabels = Some(vec![]);

        let layout = solve_layout(&fig).unwrap();
        for ax in &layout.axes {
            assert!(!ax.x_ticks.major.is_empty());
            assert!(!ax.y_ticks.major.is_empty());
            assert!(ax.x_ticks.major.iter().all(|t| t.label.is_empty()));
            assert!(ax.y_ticks.major.iter().all(|t| t.label.is_empty()));
        }
    }

    #[test]
    fn theme_override_and_axes_config_typography_and_grid_overrides() {
        use plotato_core::{AbcConfig, AbcLocation, ThemeOverride};
        use plotato_style::{FontWeight, LineStyle};

        let mut fig = FigureSpec::subplots(1, 2).with_suptitle("Main Suptitle");
        fig.grid.span_x = false;
        fig.grid.span_y = false;
        fig.abc = Some(AbcConfig {
            style: "(a)".into(),
            loc: AbcLocation::UpperLeftOuter,
        });
        fig.theme_override = Some(ThemeOverride {
            grid_linestyle: Some(LineStyle::Dashed),
            title_weight: Some(FontWeight::Bold),
            title_color: Some(Color::from_hex("#112233").unwrap()),
            label_pad: Some(9.0),
            suptitle_size: Some(15.0),
            suptitle_weight: Some(FontWeight::Normal),
            suptitle_pad: Some(11.0),
            abc_size: Some(13.0),
            abc_weight: Some(FontWeight::Medium),
            abc_color: Some(Color::from_hex("#445566").unwrap()),
            ..ThemeOverride::default()
        });
        for ax in &mut fig.axes {
            ax.config.title = Some("Panel".into());
            ax.config.xlabel = Some("X".into());
            ax.config.ylabel = Some("Y".into());
            ax.series
                .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
        }
        // Per-axes overrides on axes 1
        fig.axes[1].config.title_weight = Some(FontWeight::Normal);
        fig.axes[1].config.title_color = Some(Color::from_hex("#aa0000").unwrap());
        fig.axes[1].config.abc_size = Some(16.0);
        fig.axes[1].config.abc_color = Some(Color::from_hex("#00aa00").unwrap());
        fig.axes[1].config.label_pad_x = Some(14.0);
        fig.axes[1].config.label_pad_y = Some(16.0);
        fig.axes[1].config.grid_linestyle = Some(LineStyle::Dotted);
        fig.axes[1].config.grid_linewidth = Some(1.2);
        fig.axes[1].config.grid_alpha = Some(0.4);
        fig.axes[1].config.spine_linewidth = Some(1.5);

        let layout = solve_layout(&fig).unwrap();
        let sup = layout.suptitle.as_ref().unwrap();
        assert!((sup.font_size - 15.0).abs() < 1e-9);
        assert_eq!(sup.weight, FontWeight::Normal);

        // Axes 0 inherits ThemeOverride
        let a0 = &layout.axes[0];
        assert_eq!(layout.theme.grid_linestyle, LineStyle::Dashed);
        assert_eq!(a0.title.as_ref().unwrap().weight, FontWeight::Bold);
        assert_eq!(a0.title.as_ref().unwrap().color.to_hex(), "#112233");
        assert!((a0.abc_label.as_ref().unwrap().font_size - 13.0).abs() < 1e-9);
        assert_eq!(a0.abc_label.as_ref().unwrap().weight, FontWeight::Medium);
        assert_eq!(a0.abc_label.as_ref().unwrap().color.to_hex(), "#445566");

        // Axes 1 uses per-axes overrides
        let a1 = &layout.axes[1];
        assert_eq!(a1.title.as_ref().unwrap().weight, FontWeight::Normal);
        assert_eq!(a1.title.as_ref().unwrap().color.to_hex(), "#aa0000");
        assert!((a1.abc_label.as_ref().unwrap().font_size - 16.0).abs() < 1e-9);
        assert_eq!(a1.abc_label.as_ref().unwrap().color.to_hex(), "#00aa00");
        assert_eq!(a1.grid_linestyle, Some(LineStyle::Dotted));
        assert_eq!(a1.grid_linewidth, Some(1.2));
        assert_eq!(a1.grid_alpha, Some(0.4));
        assert_eq!(a1.spine_linewidth, Some(1.5));
        assert!(a1.xlabel.as_ref().unwrap().y > a0.xlabel.as_ref().unwrap().y + 4.0);
    }

    #[test]
    fn legend_columnspacing_pad_and_bbox_to_anchor() {
        use plotato_core::GuideAlign;

        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("Alpha"))
            .unwrap();
        fig.add_line(0, vec![0.0, 1.0], vec![1.0, 0.0], Some("Beta"))
            .unwrap();
        let entries = fig.auto_legend_entries(&GuideTarget::Axes(0));

        // 1. Larger columnspacing widens 2-column legend box
        fig.guides.push(GuideSpec::Legend {
            target: GuideTarget::Axes(0),
            loc: LegendLocation::UpperLeft,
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
            align: GuideAlign::Center,
            fancybox: None,
            shadow: false,
            columnspacing_pt: Some(4.0),
            pad_pt: Some(3.0),
            bbox_to_anchor: None,
            bbox_to_anchor_size: None,
        });
        fig.guides.push(GuideSpec::Legend {
            target: GuideTarget::Axes(0),
            loc: LegendLocation::UpperLeft,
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
            align: GuideAlign::Center,
            fancybox: None,
            shadow: false,
            columnspacing_pt: Some(24.0),
            pad_pt: Some(10.0),
            bbox_to_anchor: Some([0.5, 0.25]),
            bbox_to_anchor_size: None,
        });

        let layout = solve_layout(&fig).unwrap();
        let l_tight = &layout.legends[0];
        let l_wide = &layout.legends[1];
        let pb = layout.axes[0].plot_box;

        // Width increases by (24 - 4) + 2*(10 - 3) = 34pt
        assert!(
            ((l_wide.box_rect.width - l_tight.box_rect.width) - 34.0).abs() < 1e-6,
            "expected +34pt width delta, got {}",
            l_wide.box_rect.width - l_tight.box_rect.width
        );
        // UpperLeft with bbox_to_anchor=[0.5, 0.25] places top-left at (pb.x + 0.5*w, pb.bottom - 0.25*h)
        assert!((l_wide.box_rect.x - (pb.x + 0.5 * pb.width)).abs() < 1e-6);
        assert!((l_wide.box_rect.y - (pb.bottom() - 0.25 * pb.height)).abs() < 1e-6);
        assert_eq!(l_wide.columnspacing_pt, Some(24.0));
        assert_eq!(l_wide.pad_pt, Some(10.0));
        assert_eq!(l_wide.bbox_to_anchor, Some([0.5, 0.25]));
    }

    #[test]
    fn explicit_wspace_hspace_set_exact_inter_panel_gap() {
        let mut fig = FigureSpec::subplots(2, 2);
        fig.grid.share_x = ShareMode::None;
        fig.grid.share_y = ShareMode::None;
        for ax in &mut fig.axes {
            ax.config.xlabel = Some("Time".into());
            ax.config.ylabel = Some("Signal".into());
            ax.series
                .push(line_series(vec![0.0, 100.0], vec![0.0, 100.0], None));
        }
        fig.grid.wspace_pt = Some(14.0);
        fig.grid.hspace_pt = Some(20.0);

        let layout = solve_layout(&fig).unwrap();
        let gap_x = layout.axes[1].plot_box.x - layout.axes[0].plot_box.right();
        let gap_y = layout.axes[2].plot_box.y - layout.axes[0].plot_box.bottom();
        assert!(
            (gap_x - 14.0).abs() < 1e-6,
            "expected exact wspace gap 14pt, got {gap_x}"
        );
        assert!(
            (gap_y - 20.0).abs() < 1e-6,
            "expected exact hspace gap 20pt, got {gap_y}"
        );
    }

    #[test]
    fn dejavu_sans_theme_override_widens_legend_layout_over_default() {
        let label = "Wide Legend iiiii Label";
        let mut fig_def = FigureSpec::subplots(1, 1);
        fig_def
            .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some(label))
            .unwrap();
        fig_def.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);

        // Monospace is installed on Linux, macOS, and Windows and always measures wider
        // than proportional sans-serif on narrow-glyph strings like "iiiii".
        let mut fig_mono = fig_def.clone();
        fig_mono.theme_override = Some(plotato_core::ThemeOverride {
            font_family: Some("monospace".into()),
            ..plotato_core::ThemeOverride::default()
        });

        let lay_def = solve_layout(&fig_def).unwrap();
        let lay_mono = solve_layout(&fig_mono).unwrap();
        assert!(
            lay_mono.legends[0].box_rect.width > lay_def.legends[0].box_rect.width + 4.0,
            "monospace legend should reserve wider box ({} vs {})",
            lay_mono.legends[0].box_rect.width,
            lay_def.legends[0].box_rect.width
        );

        // When host sans-serif is narrower than DejaVu Sans (e.g., TeX Gyre Heros / Helvetica
        // alongside DejaVu Sans), the DejaVu Sans override must also widen the legend box.
        let w_def = plotato_style::measure_text_size_for_family(label, 9.0, false, "sans-serif").0;
        let w_dj = plotato_style::measure_text_size_for_family(label, 9.0, false, "DejaVu Sans").0;
        if w_dj > w_def + 1.0 {
            let mut fig_dj = fig_def.clone();
            fig_dj.theme_override = Some(plotato_core::ThemeOverride {
                font_family: Some("DejaVu Sans".into()),
                ..plotato_core::ThemeOverride::default()
            });
            let lay_dj = solve_layout(&fig_dj).unwrap();
            assert!(
                lay_dj.legends[0].box_rect.width > lay_def.legends[0].box_rect.width + 1.0,
                "DejaVu Sans legend should reserve wider box ({} vs {})",
                lay_dj.legends[0].box_rect.width,
                lay_def.legends[0].box_rect.width
            );
        }
    }

    #[test]
    fn anchored_legend_reserves_overhang_and_honors_4_tuple_size() {
        use plotato_core::GuideAlign;

        // 1. Overhanging anchor (1.02, 1.0) with UpperLeft must fit strictly inside figure canvas
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("Series A"))
            .unwrap();
        fig.add_line(0, vec![0.0, 1.0], vec![1.0, 0.0], Some("Series B"))
            .unwrap();
        let entries = fig.auto_legend_entries(&GuideTarget::Axes(0));
        fig.guides.push(GuideSpec::Legend {
            target: GuideTarget::Axes(0),
            loc: LegendLocation::UpperLeft,
            entries: entries.clone(),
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
            align: GuideAlign::Center,
            fancybox: None,
            shadow: false,
            columnspacing_pt: None,
            pad_pt: None,
            bbox_to_anchor: Some([1.02, 1.0]),
            bbox_to_anchor_size: None,
        });
        let layout = solve_layout(&fig).unwrap();
        let leg = &layout.legends[0];
        let pb = layout.axes[0].plot_box;
        assert!(
            leg.box_rect.x >= pb.right(),
            "anchored legend at x=1.02 should sit to the right of plot_box"
        );
        assert!(
            leg.box_rect.right() <= layout.figure_width_pt + 1e-6,
            "anchored legend right ({}) must fit inside figure width ({})",
            leg.box_rect.right(),
            layout.figure_width_pt
        );

        // 2. 4-tuple (0.1, 0.2, 0.6, 0.5) with LowerRight aligns bottom-right to (x+w, y)
        let mut fig4 = FigureSpec::subplots(1, 1);
        fig4.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("S1"))
            .unwrap();
        fig4.guides.push(GuideSpec::Legend {
            target: GuideTarget::Axes(0),
            loc: LegendLocation::LowerRight,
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
            align: GuideAlign::Center,
            fancybox: None,
            shadow: false,
            columnspacing_pt: None,
            pad_pt: None,
            bbox_to_anchor: Some([0.1, 0.2]),
            bbox_to_anchor_size: Some([0.6, 0.5]),
        });
        let lay4 = solve_layout(&fig4).unwrap();
        let pb4 = lay4.axes[0].plot_box;
        let leg4 = &lay4.legends[0];
        assert!((leg4.box_rect.right() - (pb4.x + 0.7 * pb4.width)).abs() < 1e-6);
        assert!((leg4.box_rect.bottom() - (pb4.bottom() - 0.2 * pb4.height)).abs() < 1e-6);
        assert_eq!(leg4.bbox_to_anchor_size, Some([0.6, 0.5]));
    }

    #[test]
    fn unshared_2x2_span_suppresses_all_duplicate_axis_labels() {
        let mut fig = FigureSpec::subplots(2, 2);
        fig.grid.share_x = ShareMode::None;
        fig.grid.share_y = ShareMode::None;
        fig.grid.span_x = true;
        fig.grid.span_y = true;
        for ax in &mut fig.axes {
            ax.config.xlabel = Some("X".into());
            ax.config.ylabel = Some("Y".into());
            ax.series
                .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
        }
        let layout = solve_layout(&fig).unwrap();
        for ax in &layout.axes {
            assert!(
                ax.xlabel.is_none(),
                "axes {} should not duplicate spanned xlabel",
                ax.axes_id
            );
            assert!(
                ax.ylabel.is_none(),
                "axes {} should not duplicate spanned ylabel",
                ax.axes_id
            );
        }
        let x_spans: Vec<_> = layout
            .span_labels
            .iter()
            .filter(|s| s.text == "X")
            .collect();
        let y_spans: Vec<_> = layout
            .span_labels
            .iter()
            .filter(|s| s.text == "Y")
            .collect();
        assert_eq!(x_spans.len(), 1);
        assert_eq!(y_spans.len(), 1);
    }

    #[test]
    fn asymmetric_errorbar_bounds_honor_xerr_low_and_yerr_low() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].series.push(SeriesSpec::ErrorBar {
            x: vec![10.0],
            y: vec![10.0],
            xerr: Some(vec![1.0]),
            yerr: Some(vec![1.0]),
            xerr_low: Some(vec![6.0]),
            yerr_low: Some(vec![7.0]),
            color: Color::BLACK,
            ecolor: None,
            linewidth: 1.0,
            elinewidth: None,
            capsize: 3.0,
            capthick: None,
            marker: MarkerShape::Circle,
            markersize: 4.0,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        let layout = solve_layout(&fig).unwrap();
        assert!(layout.axes[0].x_bounds.0 <= 4.0);
        assert!(layout.axes[0].x_bounds.1 >= 11.0);
        assert!(layout.axes[0].y_bounds.0 <= 3.0);
        assert!(layout.axes[0].y_bounds.1 >= 11.0);
    }

    #[test]
    fn asymmetric_errorbar_nan_arm_does_not_mirror_other_side() {
        // Upper-only: yerr=[0.4], yerr_low=[NaN] must NOT expand lower y_bounds below ~5.0
        let mut fig_up = FigureSpec::subplots(1, 1);
        fig_up.axes[0].series.push(SeriesSpec::ErrorBar {
            x: vec![5.0],
            y: vec![5.0],
            xerr: Some(vec![0.4]),
            yerr: Some(vec![0.4]),
            xerr_low: Some(vec![f64::NAN]),
            yerr_low: Some(vec![f64::NAN]),
            color: Color::BLACK,
            ecolor: None,
            linewidth: 0.0,
            elinewidth: None,
            capsize: 3.0,
            capthick: None,
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        let lay_up = solve_layout(&fig_up).unwrap();
        assert!(
            lay_up.axes[0].x_bounds.0 >= 4.95,
            "xerr_low=NaN must not mirror xerr downward: {:?}",
            lay_up.axes[0].x_bounds
        );
        assert!(lay_up.axes[0].x_bounds.1 >= 5.4);
        assert!(
            lay_up.axes[0].y_bounds.0 >= 4.95,
            "yerr_low=NaN must not mirror yerr downward: {:?}",
            lay_up.axes[0].y_bounds
        );
        assert!(lay_up.axes[0].y_bounds.1 >= 5.4);

        // Lower-only: yerr=[NaN], yerr_low=[0.2] must NOT expand upper y_bounds above ~5.0
        let mut fig_dn = FigureSpec::subplots(1, 1);
        fig_dn.axes[0].series.push(SeriesSpec::ErrorBar {
            x: vec![5.0],
            y: vec![5.0],
            xerr: None,
            yerr: Some(vec![f64::NAN]),
            xerr_low: None,
            yerr_low: Some(vec![0.2]),
            color: Color::BLACK,
            ecolor: None,
            linewidth: 0.0,
            elinewidth: None,
            capsize: 3.0,
            capthick: None,
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        let lay_dn = solve_layout(&fig_dn).unwrap();
        assert!(lay_dn.axes[0].y_bounds.0 <= 4.8);
        assert!(
            lay_dn.axes[0].y_bounds.1 <= 5.05,
            "yerr=NaN must not mirror yerr_low upward: {:?}",
            lay_dn.axes[0].y_bounds
        );
    }

    #[test]
    fn real_glyph_metrics_and_rich_mathtext_size_layout_accurately() {
        // Wide vs narrow legend labels reflect real glyph widths
        let mut fig_wide = FigureSpec::subplots(1, 1);
        fig_wide
            .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("WWWWWWWWWW"))
            .unwrap();
        fig_wide.add_legend(
            plotato_core::GuideTarget::Axes(0),
            plotato_core::LegendLocation::UpperRight,
            None,
            None,
        );
        let mut fig_narrow = FigureSpec::subplots(1, 1);
        fig_narrow
            .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("iiiiiiiiii"))
            .unwrap();
        fig_narrow.add_legend(
            plotato_core::GuideTarget::Axes(0),
            plotato_core::LegendLocation::UpperRight,
            None,
            None,
        );

        let lw = solve_layout(&fig_wide).unwrap();
        let ln = solve_layout(&fig_narrow).unwrap();
        assert!(
            lw.legends[0].box_rect.width > ln.legends[0].box_rect.width * 1.8,
            "WWWWWWWWWW legend ({}) should be much wider than iiiiiiiiii legend ({})",
            lw.legends[0].box_rect.width,
            ln.legends[0].box_rect.width
        );

        // Tall matrix title reserves taller top margin than plain title
        let mut fig_plain = FigureSpec::subplots(1, 1);
        fig_plain
            .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
            .unwrap();
        fig_plain.axes[0].config.title = Some("Plain Title".into());

        let mut fig_mat = FigureSpec::subplots(1, 1);
        fig_mat
            .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
            .unwrap();
        fig_mat.axes[0].config.title = Some(
            r"$\mathbb{E}[\sqrt{x^2+y^2}] = \begin{pmatrix} a & b \\ c & d \end{pmatrix}$".into(),
        );

        let lp = solve_layout(&fig_plain).unwrap();
        let lm = solve_layout(&fig_mat).unwrap();
        assert!(
            lm.axes[0].plot_box.y > lp.axes[0].plot_box.y + 4.0,
            "matrix title should reserve extra top margin (mat y={} vs plain y={})",
            lm.axes[0].plot_box.y,
            lp.axes[0].plot_box.y
        );
    }

    #[test]
    fn text_mode_typst_and_plain_metrics_control_layout() {
        let styled = "#text(fill: red)[$x$]";
        let (w_typst, _) =
            measure_text_for_mode(styled, 9.0, false, "TeX Gyre Heros", TextMode::Typst);
        let (w_x, _) = measure_text_for_mode("x", 9.0, false, "TeX Gyre Heros", TextMode::Plain);
        let (w_plain_raw, _) =
            measure_text_for_mode(styled, 9.0, false, "TeX Gyre Heros", TextMode::Plain);
        assert!(
            (w_typst - w_x).abs() < 1.0,
            "Typst mode should measure `{styled}` (~{w_x:.2}pt), got {w_typst:.2}pt"
        );
        assert!(
            w_plain_raw > w_typst * 5.0,
            "Plain mode should measure raw markup length ({w_plain_raw:.2}pt vs {w_typst:.2}pt)"
        );

        // Plain mode keeps literal `$` signs when measuring `"$5 to $10"`
        let (w_plain_price, _) = measure_text_for_mode(
            "Cost: $5 to $10",
            9.0,
            false,
            "TeX Gyre Heros",
            TextMode::Plain,
        );
        let (w_math_price, _) = measure_text_for_mode(
            "Cost: $5 to $10",
            9.0,
            false,
            "TeX Gyre Heros",
            TextMode::MathText,
        );
        assert!(
            w_plain_price > w_math_price + 3.0,
            "Plain mode keeps both literal `$` glyphs ({w_plain_price:.2}pt > {w_math_price:.2}pt)"
        );

        // Legend box width in Typst mode matches stripped visible text rather than markup syntax
        let mut fig_typst = FigureSpec::subplots(1, 1).with_text_mode(TextMode::Typst);
        fig_typst.axes[0].series.push(line_series(
            vec![0.0, 1.0],
            vec![0.0, 1.0],
            Some("#text(fill: red, weight: \"bold\")[$x$]"),
        ));
        fig_typst.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);

        let mut fig_plain = FigureSpec::subplots(1, 1).with_text_mode(TextMode::Plain);
        fig_plain.axes[0].series.push(line_series(
            vec![0.0, 1.0],
            vec![0.0, 1.0],
            Some("#text(fill: red, weight: \"bold\")[$x$]"),
        ));
        fig_plain.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);

        let lt = solve_layout(&fig_typst).unwrap();
        let lp = solve_layout(&fig_plain).unwrap();
        assert!(
            lp.legends[0].box_rect.width > lt.legends[0].box_rect.width * 2.0,
            "Typst legend ({:.1}pt) should be much narrower than raw Plain legend ({:.1}pt)",
            lt.legends[0].box_rect.width,
            lp.legends[0].box_rect.width
        );
    }

    #[test]
    fn rotated_ylabel_and_xlabel_reserve_rotated_extents_and_stay_in_bounds() {
        let mut fig_vert = FigureSpec::subplots(1, 1);
        fig_vert.size_in = Some((4.8, 3.0));
        fig_vert.axes[0].config.ylabel = Some("HorizontalState".to_string());
        fig_vert.axes[0].config.xlabel = Some("BottomAxisLabel".to_string());
        fig_vert.axes[0]
            .series
            .push(line_series(vec![0.0, 1.0], vec![0.0, 100.0], None));

        let mut fig_rot = fig_vert.clone();
        fig_rot.axes[0].config.ylabel_rotation = Some(0.0);
        fig_rot.axes[0].config.xlabel_rotation = Some(-45.0);

        let lv = solve_layout(&fig_vert).unwrap();
        let lr = solve_layout(&fig_rot).unwrap();

        let ylv = lv.axes[0].ylabel.as_ref().unwrap();
        let ylr = lr.axes[0].ylabel.as_ref().unwrap();
        assert!((ylv.rotation_deg - (-90.0)).abs() < 1e-6);
        assert!(ylr.rotation_deg.abs() < 1e-6);

        // Horizontal ylabel must reserve much wider left gutter than vertical ylabel
        assert!(
            lr.axes[0].plot_box.x > lv.axes[0].plot_box.x + 25.0,
            "horizontal ylabel should push plot_box.x right: vert={:.1}, horiz={:.1}",
            lv.axes[0].plot_box.x,
            lr.axes[0].plot_box.x
        );
        // Horizontal ylabel center must keep its left edge inside canvas (>= 0)
        let (lw, _) = measure_text_for_mode(
            &ylr.text,
            ylr.font_size,
            false,
            lr.theme.font_family_stack().as_ref(),
            fig_rot.text_mode,
        );
        assert!(
            ylr.x - 0.5 * lw >= 0.0,
            "horizontal ylabel left edge clipped: x={:.1}, lw={:.1}",
            ylr.x,
            lw
        );

        // Rotated xlabel must reserve taller bottom gutter than horizontal xlabel
        let xlr = lr.axes[0].xlabel.as_ref().unwrap();
        assert!((xlr.rotation_deg - (-45.0)).abs() < 1e-6);
        assert!(
            lr.axes[0].plot_box.bottom() < lv.axes[0].plot_box.bottom() - 10.0,
            "rotated xlabel should raise plot_box.bottom(): vert={:.1}, rot={:.1}",
            lv.axes[0].plot_box.bottom(),
            lr.axes[0].plot_box.bottom()
        );
    }

    #[test]
    fn explicit_colorbar_ticks_flag_set_when_custom_ticks_provided() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0]
            .series
            .push(line_series(vec![0.0, 4.0], vec![0.0, 1.0], None));
        fig.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Figure,
            side: Side::Right,
            colormap: "Viridis".to_string(),
            vmin: -0.5,
            vmax: 4.5,
            label: None,
            ticks: Some(vec![0.0, 1.0, 2.0, 3.0, 4.0]),
            width_pt: None,
            pad_pt: None,
            extend: ColorbarExtend::Neither,
            inset: None,
            norm: Some(plotato_core::ColorNorm::Boundary(vec![
                -0.5, 0.5, 1.5, 2.5, 3.5, 4.5,
            ])),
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
            id: Some(1),
        });
        let layout = solve_layout(&fig).unwrap();
        assert!(layout.colorbars[0].explicit_ticks);
        assert_eq!(layout.colorbars[0].ticks.major.len(), 5);
    }

    #[test]
    fn span_labels_preserve_uniform_rotations_and_keep_mismatched_rotations_separate() {
        // Uniform rotated labels on a 2x2 grid collapse cleanly with preserved rotation and gutter
        let mut fig = FigureSpec::subplots(2, 2);
        fig.size_in = Some((6.0, 4.5));
        for ax in &mut fig.axes {
            ax.config.xlabel = Some("SharedXLabel".to_string());
            ax.config.xlabel_rotation = Some(-30.0);
            ax.config.ylabel = Some("SharedYLabel".to_string());
            ax.config.ylabel_rotation = Some(0.0);
            ax.series
                .push(line_series(vec![0.0, 1.0], vec![0.0, 10.0], None));
        }

        let mut fig_default_rot = fig.clone();
        for ax in &mut fig_default_rot.axes {
            ax.config.xlabel_rotation = None;
            ax.config.ylabel_rotation = None;
        }

        let l_rot = solve_layout(&fig).unwrap();
        let l_def = solve_layout(&fig_default_rot).unwrap();

        let sx = l_rot
            .span_labels
            .iter()
            .find(|l| l.text == "SharedXLabel")
            .expect("expected collapsed spanning xlabel");
        let sy = l_rot
            .span_labels
            .iter()
            .find(|l| l.text == "SharedYLabel")
            .expect("expected collapsed spanning ylabel");
        assert!((sx.rotation_deg - (-30.0)).abs() < 1e-6);
        assert!(sy.rotation_deg.abs() < 1e-6);
        // Horizontal spanning ylabel must reserve wider left gutter than vertical spanning ylabel
        assert!(
            l_rot.axes[0].plot_box.x > l_def.axes[0].plot_box.x + 20.0,
            "horizontal spanning ylabel should widen left gutter: rot={:.1}, def={:.1}",
            l_rot.axes[0].plot_box.x,
            l_def.axes[0].plot_box.x
        );
        // Tilted spanning xlabel must reserve taller bottom gutter
        assert!(
            l_rot.axes[2].plot_box.bottom() < l_def.axes[2].plot_box.bottom() - 8.0,
            "tilted spanning xlabel should raise bottom edge: rot={:.1}, def={:.1}",
            l_rot.axes[2].plot_box.bottom(),
            l_def.axes[2].plot_box.bottom()
        );

        // Mismatched per-axis rotations must NOT collapse into a single span label
        let mut fig_mismatch = fig.clone();
        fig_mismatch.axes[2].config.xlabel_rotation = Some(0.0);
        fig_mismatch.axes[3].config.xlabel_rotation = Some(-30.0);
        fig_mismatch.axes[0].config.ylabel_rotation = Some(0.0);
        fig_mismatch.axes[2].config.ylabel_rotation = Some(-90.0);
        let l_mis = solve_layout(&fig_mismatch).unwrap();
        assert!(
            !l_mis.span_labels.iter().any(|l| l.text == "SharedXLabel"),
            "mismatched xlabel rotations must not collapse"
        );
        assert!(
            !l_mis.span_labels.iter().any(|l| l.text == "SharedYLabel"),
            "mismatched ylabel rotations must not collapse"
        );
        assert!(l_mis.axes[2].xlabel.as_ref().unwrap().rotation_deg.abs() < 1e-6);
        assert!((l_mis.axes[3].xlabel.as_ref().unwrap().rotation_deg - (-30.0)).abs() < 1e-6);
        assert!(l_mis.axes[0].ylabel.as_ref().unwrap().rotation_deg.abs() < 1e-6);
        assert!((l_mis.axes[2].ylabel.as_ref().unwrap().rotation_deg - (-90.0)).abs() < 1e-6);
    }

    #[test]
    fn share_group_preserves_exact_shared_bounds_with_twins_and_bars_in_unshared_plate() {
        let mut shared = FigureSpec::subplots(2, 1);
        shared.grid.share_x = ShareMode::Auto;
        shared.axes[0]
            .series
            .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
        let mut twin = AxesSpec::new(2, shared.axes[0].cell);
        twin.series
            .push(line_series(vec![100.0, 200.0], vec![1.0, 2.0], None));
        shared.axes[0].twin_x = Some(Box::new(twin));
        shared.axes[1]
            .series
            .push(line_series(vec![4.0, 5.0], vec![0.0, 1.0], None));

        let mut other = FigureSpec::subplots(1, 1);
        other.axes[0]
            .series
            .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));

        let src_layout = solve_layout(&shared).unwrap();
        let composed = plotato_core::compose_h(
            &[&shared, &other],
            None,
            &plotato_core::ComposeOptions::default(),
        )
        .unwrap();
        let comp_layout = solve_layout(&composed).unwrap();

        assert_eq!(comp_layout.axes[0].x_bounds, src_layout.axes[0].x_bounds);
        assert_eq!(comp_layout.axes[1].x_bounds, src_layout.axes[1].x_bounds);
        assert_eq!(comp_layout.axes[0].x_bounds, (-10.0, 210.0));
        // Unrelated sibling keeps independent bounds
        assert_ne!(comp_layout.axes[2].x_bounds, (-10.0, 210.0));
    }
}
