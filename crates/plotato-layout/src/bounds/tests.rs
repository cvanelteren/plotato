use super::*;
use plotato_core::{AxesConfig, GridCell, StepMode};
use plotato_style::{Color, LineStyle, MarkerShape, Theme};

fn make_line_axes(xscale: ScaleKind, yscale: ScaleKind, x: Vec<f64>, y: Vec<f64>) -> AxesSpec {
    let cfg = AxesConfig {
        xscale,
        yscale,
        ..Default::default()
    };
    let mut ax = AxesSpec::new(
        0,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    );
    ax.config = cfg;
    if !x.is_empty() && !y.is_empty() {
        ax.series.push(SeriesSpec::Line {
            x,
            y,
            label: None,
            color: Color::BLACK,
            linewidth: 1.45,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 4.0,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 2,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
    }
    ax
}

#[test]
fn new_scale_kinds_empty_and_data_bounds() {
    let theme = Theme::ultraplot();

    // Empty bounds
    let empty_logit = make_line_axes(ScaleKind::Logit, ScaleKind::Inverse, vec![], vec![]);
    let b1 = resolve_single_axes_bounds(&empty_logit, &theme);
    assert_eq!(b1.x_bounds, (0.01, 0.99));
    assert_eq!(b1.y_bounds, (0.1, 1.0));

    let empty_lats = make_line_axes(
        ScaleKind::SineLat,
        ScaleKind::MercatorLat { thresh: 85.0 },
        vec![],
        vec![],
    );
    let b2 = resolve_single_axes_bounds(&empty_lats, &theme);
    assert_eq!(b2.x_bounds, (-90.0, 90.0));
    assert_eq!(b2.y_bounds, (-85.0, 85.0));

    // Data bounds with margin stay strictly in valid scale domains
    let ax_logit_inv = make_line_axes(
        ScaleKind::Logit,
        ScaleKind::Inverse,
        vec![0.05, 0.5, 0.95],
        vec![0.1, 1.0, 100.0],
    );
    let b3 = resolve_single_axes_bounds(&ax_logit_inv, &theme);
    assert!(b3.x_bounds.0 > 0.0 && b3.x_bounds.0 < 0.05);
    assert!(b3.x_bounds.1 > 0.95 && b3.x_bounds.1 < 1.0);
    assert!(b3.y_bounds.0 > 0.0 && b3.y_bounds.0 < 0.1);
    assert!(b3.y_bounds.1 > 100.0 && b3.y_bounds.1.is_finite());

    // Power + Latitude clamping
    let ax_pow_lat = make_line_axes(
        ScaleKind::Power {
            gamma: 0.5,
            inverse: false,
        },
        ScaleKind::MercatorLat { thresh: 85.0 },
        vec![-16.0, 16.0],
        vec![-85.0, 85.0],
    );
    let b4 = resolve_single_axes_bounds(&ax_pow_lat, &theme);
    assert!(b4.x_bounds.0 < -16.0 && b4.x_bounds.1 > 16.0);
    assert!(b4.y_bounds.0 >= -85.0 && b4.y_bounds.1 <= 85.0);

    // Logicle: empty bounds and biexponential negative/zero/positive bounds
    let empty_logicle = make_line_axes(
        ScaleKind::logicle_default(),
        ScaleKind::logicle_default(),
        vec![],
        vec![],
    );
    let b5 = resolve_single_axes_bounds(&empty_logicle, &theme);
    assert_eq!(b5.x_bounds, (0.0, 1.0));
    assert_eq!(b5.y_bounds, (0.0, 1.0));

    let ax_logicle = make_line_axes(
        ScaleKind::logicle_default(),
        ScaleKind::logicle_default(),
        vec![-250.0, 0.0, 100.0, 10_000.0, 200_000.0],
        vec![-100.0, 0.0, 500.0, 50_000.0, 150_000.0],
    );
    let b6 = resolve_single_axes_bounds(&ax_logicle, &theme);
    assert!(b6.x_bounds.0.is_finite() && b6.x_bounds.0 < -250.0);
    assert!(b6.x_bounds.1.is_finite() && b6.x_bounds.1 > 200_000.0);
    assert!(b6.y_bounds.0.is_finite() && b6.y_bounds.0 < -100.0);
    assert!(b6.y_bounds.1.is_finite() && b6.y_bounds.1 > 150_000.0);
}

#[test]
fn logit_bounds_ignore_boundary_and_out_of_range_values() {
    let theme = Theme::ultraplot();
    let ax = make_line_axes(
        ScaleKind::Logit,
        ScaleKind::Linear,
        vec![-0.2, 0.0, 0.2, 0.5, 0.8, 1.0, 1.5],
        vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    );
    let b = resolve_single_axes_bounds(&ax, &theme);
    // Should bound around interior (0.2, 0.8) with 5% margin, NOT collapse to (0.01, 0.99) or 1e-7
    assert!(
        b.x_bounds.0 > 0.10 && b.x_bounds.0 < 0.20,
        "lo={}",
        b.x_bounds.0
    );
    assert!(
        b.x_bounds.1 > 0.80 && b.x_bounds.1 < 0.90,
        "hi={}",
        b.x_bounds.1
    );

    // Only out-of-range / boundary values -> clean fallback to (0.01, 0.99)
    let ax_only_boundary = make_line_axes(
        ScaleKind::Logit,
        ScaleKind::Linear,
        vec![0.0, 1.0],
        vec![0.0, 1.0],
    );
    let b_empty = resolve_single_axes_bounds(&ax_only_boundary, &theme);
    assert_eq!(b_empty.x_bounds, (0.01, 0.99));
}

#[test]
fn inbounds_clips_auto_axis_for_all_1d_series_and_falls_back() {
    let theme = Theme::ultraplot();

    // 1. Line: xlim explicit -> Y auto clipped to visible X slice
    let mut ax = make_line_axes(
        ScaleKind::Linear,
        ScaleKind::Linear,
        vec![0.0, 2.0, 3.0, 4.0, 10.0],
        vec![-100.0, 10.0, 12.0, 14.0, 500.0],
    );
    ax.config.xlim = Some((2.0, 4.0));
    ax.config.inbounds = false;
    let b_full = resolve_single_axes_bounds(&ax, &theme);
    assert!(b_full.y_bounds.0 < -100.0 && b_full.y_bounds.1 > 500.0);

    ax.config.inbounds = true;
    let b_in = resolve_single_axes_bounds(&ax, &theme);
    // Visible Y is [10, 14] with 5% margin => [9.8, 14.2]
    assert!((b_in.y_bounds.0 - 9.8).abs() < 1e-9);
    assert!((b_in.y_bounds.1 - 14.2).abs() < 1e-9);

    // Reversed xlim (4.0, 2.0) behaves identically
    ax.config.xlim = Some((4.0, 2.0));
    let b_rev = resolve_single_axes_bounds(&ax, &theme);
    assert!((b_rev.y_bounds.0 - 9.8).abs() < 1e-9);
    assert!((b_rev.y_bounds.1 - 14.2).abs() < 1e-9);

    // Empty X slice falls back safely to full Y range
    ax.config.xlim = Some((5.0, 9.0));
    let b_fallback = resolve_single_axes_bounds(&ax, &theme);
    assert_eq!(b_fallback.y_bounds, b_full.y_bounds);

    // 2. Symmetric: ylim explicit -> X auto clipped to visible Y slice
    let mut ax_sym = make_line_axes(
        ScaleKind::Linear,
        ScaleKind::Linear,
        vec![-50.0, 1.0, 3.0, 5.0, 200.0],
        vec![0.0, 10.0, 15.0, 20.0, 100.0],
    );
    ax_sym.config.ylim = Some((10.0, 20.0));
    ax_sym.config.inbounds = true;
    let b_sym = resolve_single_axes_bounds(&ax_sym, &theme);
    // Visible X is [1, 5] with 5% margin => [0.8, 5.2]
    assert!((b_sym.x_bounds.0 - 0.8).abs() < 1e-9);
    assert!((b_sym.x_bounds.1 - 5.2).abs() < 1e-9);

    // 3. ErrorBar, FillBetween, Stem, Bar
    let mut ax_eb = AxesSpec::new(
        1,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    );
    ax_eb.config.xlim = Some((1.5, 2.5));
    ax_eb.config.inbounds = true;
    ax_eb.series.push(SeriesSpec::ErrorBar {
        x: vec![0.0, 2.0, 5.0],
        y: vec![100.0, 10.0, -100.0],
        xerr: None,
        yerr: Some(vec![1.0, 2.0, 1.0]),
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
    let b_eb = resolve_single_axes_bounds(&ax_eb, &theme);
    // Visible Y is 10 +/- 2 => [8, 12] with 5% margin => [7.8, 12.2]
    assert!((b_eb.y_bounds.0 - 7.8).abs() < 1e-9);
    assert!((b_eb.y_bounds.1 - 12.2).abs() < 1e-9);

    let mut ax_fb = AxesSpec::new(
        2,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    );
    ax_fb.config.xlim = Some((1.0, 2.0));
    ax_fb.config.inbounds = true;
    ax_fb.series.push(SeriesSpec::FillBetween {
        x: vec![0.0, 1.0, 2.0, 5.0],
        y1: vec![-50.0, 2.0, 4.0, -50.0],
        y2: vec![50.0, 6.0, 8.0, 50.0],
        color: Color::BLACK,
        alpha: 0.3,
        edgecolor: None,
        edgewidth: 0.0,
        label: None,
        hatch: plotato_style::HatchPattern::None,
        zorder: 1,
    });
    let b_fb = resolve_single_axes_bounds(&ax_fb, &theme);
    // Visible Y is [2, 8] with 5% margin => [1.7, 8.3]
    assert!((b_fb.y_bounds.0 - 1.7).abs() < 1e-9);
    assert!((b_fb.y_bounds.1 - 8.3).abs() < 1e-9);

    let mut ax_stem = AxesSpec::new(
        3,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    );
    ax_stem.config.xlim = Some((1.0, 2.0));
    ax_stem.config.inbounds = true;
    ax_stem.series.push(SeriesSpec::Stem {
        x: vec![0.0, 1.5, 4.0],
        y: vec![99.0, 4.0, -99.0],
        baseline: 0.0,
        line_color: Color::BLACK,
        marker_color: Color::BLACK,
        linewidth: 1.0,
        markersize: 4.0,
        alpha: 1.0,
        label: None,
        zorder: 1,
    });
    let b_stem = resolve_single_axes_bounds(&ax_stem, &theme);
    // Visible Y is [0, 4] with 5% margin => [-0.2, 4.2]
    assert!((b_stem.y_bounds.0 - (-0.2)).abs() < 1e-9);
    assert!((b_stem.y_bounds.1 - 4.2).abs() < 1e-9);

    let mut ax_bar = AxesSpec::new(
        4,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    );
    ax_bar.config.xlim = Some((0.5, 2.5));
    ax_bar.config.inbounds = true;
    ax_bar.series.push(SeriesSpec::Bar {
        positions: vec![0.0, 1.0, 2.0, 3.0],
        heights: vec![100.0, 4.0, 8.0, 200.0],
        bottoms: None,
        width: 0.8,
        horizontal: false,
        color: Color::BLACK,
        edgecolor: None,
        edgewidth: 0.5,
        alpha: 1.0,
        label: None,
        category_labels: None,
        hatch: plotato_style::HatchPattern::None,
        zorder: 1,
    });
    let b_bar = resolve_single_axes_bounds(&ax_bar, &theme);
    // Zero-anchored bar on [0, 8] with 5% top margin => [0.0, 8.4]
    assert!((b_bar.y_bounds.0 - 0.0).abs() < 1e-9);
    assert!((b_bar.y_bounds.1 - 8.4).abs() < 1e-9);
}

#[test]
fn filter_ticks_to_spine_bounds_clips_major_and_minor() {
    use plotato_core::Tick;

    let mut ticks = TickResult {
        major: [0.0, 1.0, 2.0, 3.0, 4.0]
            .into_iter()
            .map(|v| Tick {
                value: v,
                label: format!("{v}"),
                is_major: true,
            })
            .collect(),
        minor: vec![0.5, 1.5, 2.5, 3.5],
        step: 1.0,
    };

    // None is a no-op
    filter_ticks_to_spine_bounds(&mut ticks, None);
    assert_eq!(ticks.major.len(), 5);
    assert_eq!(ticks.minor.len(), 4);

    // Clip to reversed (3.0, 1.0) -> keeps [1.0, 3.0]
    filter_ticks_to_spine_bounds(&mut ticks, Some((3.0, 1.0)));
    let major_vals: Vec<f64> = ticks.major.iter().map(|t| t.value).collect();
    assert_eq!(major_vals, vec![1.0, 2.0, 3.0]);
    assert_eq!(ticks.minor, vec![1.5, 2.5]);
}
