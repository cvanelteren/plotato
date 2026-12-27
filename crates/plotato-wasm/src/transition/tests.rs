use super::*;
use plotato_core::{FigureSpec, ScaleKind, SeriesSpec};
use plotato_style::Color;

#[test]
fn easing_curves_hit_exact_endpoints_and_expected_shapes() {
    for easing in [
        Easing::Linear,
        Easing::QuadOut,
        Easing::CubicInOut,
        Easing::ExpOut,
        Easing::Spring,
    ] {
        assert_eq!(easing.eval(-0.5), 0.0);
        assert_eq!(easing.eval(0.0), 0.0);
        assert_eq!(easing.eval(f64::NAN), 0.0);
        assert_eq!(easing.eval(1.0), 1.0);
        assert_eq!(easing.eval(1.5), 1.0);
        assert_eq!(Easing::from_name(easing.canonical_name()), Some(easing));
    }
    assert!((Easing::Linear.eval(0.5) - 0.5).abs() < 1e-12);
    assert!((Easing::QuadOut.eval(0.5) - 0.75).abs() < 1e-12);
    assert!((Easing::CubicInOut.eval(0.5) - 0.5).abs() < 1e-12);
    assert!(Easing::CubicInOut.eval(0.25) < 0.25);
    assert!(Easing::CubicInOut.eval(0.75) > 0.75);
    assert!(Easing::ExpOut.eval(0.5) > 0.95);
    // Spring exhibits controlled overshoot near t = pi/10 (~0.314)
    assert!(Easing::Spring.eval(0.314) > 1.05);
}

#[test]
fn linear_rgb_color_interpolation_is_gamma_correct() {
    let mid = lerp_color_linear_rgb(Color::BLACK, Color::WHITE, 0.5);
    // Linear midpoint 0.5 corresponds to ~0.735 in sRGB, not 0.5.
    assert!(mid.r > 0.72 && mid.r < 0.75, "got {}", mid.r);
    assert_eq!(
        lerp_color_linear_rgb(Color::BLACK, Color::WHITE, 0.0),
        Color::BLACK
    );
    assert_eq!(
        lerp_color_linear_rgb(Color::BLACK, Color::WHITE, 1.0),
        Color::WHITE
    );
}

#[test]
fn interpolate_specs_tweens_limits_series_nan_gaps_and_enter_exit() {
    let mut from = FigureSpec::subplots(1, 1).with_size_in(6.0, 4.0);
    from.axes[0].set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
    from.add_line(
        0,
        vec![0.0, 1.0, 2.0],
        vec![1.0, f64::NAN, 5.0],
        Some("Shared"),
    )
    .unwrap();
    from.add_scatter(0, vec![1.0, 2.0], vec![2.0, 4.0], Some("Exiting"))
        .unwrap();

    let mut to = FigureSpec::subplots(1, 1).with_size_in(8.0, 6.0);
    to.axes[0].set_xlim(2.0, 20.0).set_ylim(-10.0, 30.0);
    to.add_line(
        0,
        vec![0.0, 1.0, 2.0, 3.0],
        vec![3.0, f64::NAN, 9.0, 11.0],
        Some("Shared"),
    )
    .unwrap();
    to.add_bar(0, vec![0.0, 1.0], vec![4.0, 8.0], 0.8, Some("Entering"))
        .unwrap();

    // Exact boundaries (compare via JSON because NaN != NaN under PartialEq)
    assert_eq!(
        interpolate_specs(&from, &to, 0.0, Easing::Linear)
            .to_json()
            .unwrap(),
        from.to_json().unwrap()
    );
    assert_eq!(
        interpolate_specs(&from, &to, 1.0, Easing::Linear)
            .to_json()
            .unwrap(),
        to.to_json().unwrap()
    );

    let mid = interpolate_specs(&from, &to, 0.5, Easing::Linear);
    mid.validate().unwrap();
    assert_eq!(mid.size_in, Some((7.0, 5.0)));
    assert_eq!(mid.axes[0].config.xlim, Some((1.0, 15.0)));
    assert_eq!(mid.axes[0].config.ylim, Some((-5.0, 20.0)));

    // 3 series at midpoint: Shared (interpolated), Exiting (alpha 0.5), Entering (alpha 0.5)
    assert_eq!(mid.axes[0].series.len(), 3);
    match &mid.axes[0].series[0] {
        SeriesSpec::Line { x, y, .. } => {
            assert_eq!(x.len(), 4);
            assert!((y[0] - 2.0).abs() < 1e-9);
            assert!(y[1].is_nan());
            assert!((y[2] - 7.0).abs() < 1e-9);
            assert!((y[3] - 8.0).abs() < 1e-9); // padded from last finite (5.0 -> 11.0)
        }
        other => panic!("expected Line, got {other:?}"),
    }
    match &mid.axes[0].series[1] {
        SeriesSpec::Scatter { alpha, label, .. } => {
            assert_eq!(label.as_deref(), Some("Exiting"));
            assert!((*alpha - 0.5).abs() < 1e-6);
        }
        other => panic!("expected exiting Scatter, got {other:?}"),
    }
    match &mid.axes[0].series[2] {
        SeriesSpec::Bar { alpha, label, .. } => {
            assert_eq!(label.as_deref(), Some("Entering"));
            assert!((*alpha - 0.5).abs() < 1e-6);
        }
        other => panic!("expected entering Bar, got {other:?}"),
    }
}

#[test]
fn spring_log_scale_limits_and_bar_color_interpolation_stay_valid() {
    let mut from = FigureSpec::subplots(1, 1);
    from.axes[0].config.yscale = ScaleKind::Log { base: 10.0 };
    from.axes[0].set_xlim(0.0, 4.0).set_ylim(1.0, 100.0);
    from.axes[0].add_series(SeriesSpec::Bar {
        positions: vec![1.0, 2.0],
        heights: vec![10.0, 20.0],
        bottoms: None,
        width: 0.4,
        horizontal: false,
        color: Color::rgb(0.0, 0.0, 1.0),
        edgecolor: None,
        edgewidth: 0.5,
        alpha: 1.0,
        label: Some("Metrics".into()),
        category_labels: None,
        hatch: plotato_style::HatchPattern::None,
        zorder: 1,
    });

    let mut to = FigureSpec::subplots(1, 1);
    to.axes[0].config.yscale = ScaleKind::Log { base: 10.0 };
    to.axes[0].set_xlim(0.0, 8.0).set_ylim(10.0, 10000.0);
    to.axes[0].add_series(SeriesSpec::Bar {
        positions: vec![1.0, 2.0, 3.0],
        heights: vec![50.0, 80.0, 120.0],
        bottoms: None,
        width: 0.8,
        horizontal: false,
        color: Color::rgb(1.0, 0.0, 0.0),
        edgecolor: None,
        edgewidth: 1.5,
        alpha: 0.6,
        label: Some("Metrics".into()),
        category_labels: None,
        hatch: plotato_style::HatchPattern::None,
        zorder: 1,
    });

    for step in 0..=10 {
        let t = step as f64 / 10.0;
        let frame = interpolate_specs(&from, &to, t, Easing::Spring);
        frame.validate().unwrap();
        let (ylo, yhi) = frame.axes[0].config.ylim.unwrap();
        assert!(ylo > 0.0 && yhi > 0.0, "log ylim must stay > 0 at t={t}");
    }

    let mid_lin = interpolate_specs(&from, &to, 0.5, Easing::Linear);
    let (ylo, yhi) = mid_lin.axes[0].config.ylim.unwrap();
    // Geometric midpoints: sqrt(1*10) ~ 3.162, sqrt(100*10000) = 1000
    assert!((ylo - 10.0_f64.sqrt()).abs() < 1e-6);
    assert!((yhi - 1000.0).abs() < 1e-6);
    match &mid_lin.axes[0].series[0] {
        SeriesSpec::Bar {
            heights,
            width,
            alpha,
            color,
            ..
        } => {
            assert_eq!(heights.len(), 3);
            assert!((heights[0] - 30.0).abs() < 1e-6);
            assert!((heights[1] - 50.0).abs() < 1e-6);
            assert!((heights[2] - 60.0).abs() < 1e-6);
            assert!((*width - 0.6).abs() < 1e-6);
            assert!((*alpha - 0.8).abs() < 1e-6);
            assert!(color.r > 0.7 && color.b > 0.7);
        }
        other => panic!("expected Bar, got {other:?}"),
    }
}
