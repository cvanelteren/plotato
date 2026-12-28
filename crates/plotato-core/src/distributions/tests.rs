use super::*;
use crate::spec::{FigureSpec, PatchSpec, SeriesSpec};
use plotato_style::Color;

fn sample_groups() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let g0: Vec<f64> = (0..40)
        .map(|i| -1.5 + 3.0 * (i as f64 / 39.0) + ((i * 7) % 5) as f64 * 0.08)
        .collect();
    let g1: Vec<f64> = (0..45)
        .map(|i| 0.5 + 2.6 * (i as f64 / 44.0) + ((i * 11) % 7) as f64 * 0.06)
        .collect();
    let g2: Vec<f64> = (0..35)
        .map(|i| 2.0 + 3.2 * (i as f64 / 34.0) - ((i * 13) % 5) as f64 * 0.07)
        .collect();
    (g0, g1, g2)
}

#[test]
fn raincloud_horizontal_emits_cloud_box_median_mean_and_rain() {
    let (g0, g1, g2) = sample_groups();
    let groups: [(&str, &[f64]); 3] = [("Control", &g0), ("Low", &g1), ("High", &g2)];
    let mut fig = FigureSpec::subplots(1, 1);
    let theme = fig.effective_theme();
    let cfg = RaincloudConfig {
        horizontal: true,
        show_means: true,
        ..RaincloudConfig::default()
    };

    apply_raincloud(&mut fig.axes[0], &groups, &cfg, &theme);
    fig.validate().expect("raincloud figure must validate");

    let ax = &fig.axes[0];
    // Per group: 1 cloud polygon + 1 box rect + 1 median rect + 1 mean diamond polygon = 4 patches
    assert_eq!(ax.patches.len(), 12);
    let poly_count = ax
        .patches
        .iter()
        .filter(|p| matches!(p, PatchSpec::Polygon { .. }))
        .count();
    let rect_count = ax
        .patches
        .iter()
        .filter(|p| matches!(p, PatchSpec::Rect { .. }))
        .count();
    assert_eq!(poly_count, 6); // 3 clouds + 3 mean diamonds
    assert_eq!(rect_count, 6); // 3 quartile boxes + 3 median bars

    // Per group: 4 whisker/cap lines + 1 rain scatter = 5 series
    let scatter_count = ax
        .series
        .iter()
        .filter(|s| matches!(s, SeriesSpec::Scatter { .. }))
        .count();
    let line_count = ax
        .series
        .iter()
        .filter(|s| matches!(s, SeriesSpec::Line { .. }))
        .count();
    assert_eq!(scatter_count, 3);
    assert_eq!(line_count, 12);

    // Horizontal raincloud sets yticks & yticklabels
    assert_eq!(ax.config.yticks.as_deref(), Some(&[0.0, 1.0, 2.0][..]));
    assert_eq!(
        ax.config.yticklabels.as_deref(),
        Some(&["Control".to_string(), "Low".to_string(), "High".to_string()][..])
    );
    assert!(ax.config.xlim.is_some());
    assert!(ax.config.ylim.is_some());
}

#[test]
fn raincloud_vertical_and_component_toggles_work() {
    let (g0, g1, _) = sample_groups();
    let groups: [(&str, &[f64]); 2] = [("A", &g0), ("B", &g1)];
    let mut fig = FigureSpec::subplots(1, 1);
    let theme = fig.effective_theme();
    let cfg = RaincloudConfig {
        horizontal: false,
        show_box: false,
        show_rain: true,
        show_cloud: true,
        ..RaincloudConfig::default()
    };

    apply_raincloud(&mut fig.axes[0], &groups, &cfg, &theme);
    fig.validate().expect("vertical raincloud must validate");

    let ax = &fig.axes[0];
    assert_eq!(ax.patches.len(), 2); // only 2 clouds
    assert_eq!(ax.series.len(), 2); // only 2 rain scatters
    assert_eq!(ax.config.xticks.as_deref(), Some(&[0.0, 1.0][..]));
    assert_eq!(
        ax.config.xticklabels.as_deref(),
        Some(&["A".to_string(), "B".to_string()][..])
    );
}

#[test]
fn raincloud_is_deterministic_and_handles_edge_cases() {
    let constant = [5.0, 5.0, 5.0, f64::NAN, f64::INFINITY];
    let empty: [f64; 0] = [];
    let groups: [(&str, &[f64]); 2] = [("Const", &constant), ("Empty", &empty)];

    let mut fig1 = FigureSpec::subplots(1, 1);
    let mut fig2 = FigureSpec::subplots(1, 1);
    let theme = fig1.effective_theme();
    let cfg = RaincloudConfig::default();

    apply_raincloud(&mut fig1.axes[0], &groups, &cfg, &theme);
    apply_raincloud(&mut fig2.axes[0], &groups, &cfg, &theme);
    assert_eq!(
        fig1.axes[0], fig2.axes[0],
        "raincloud must be deterministic"
    );
    fig1.validate()
        .expect("constant/empty groups must validate");

    // All-empty input is a clean no-op
    let mut fig_empty = FigureSpec::subplots(1, 1);
    apply_raincloud(&mut fig_empty.axes[0], &[], &cfg, &theme);
    assert!(fig_empty.axes[0].patches.is_empty());
    assert!(fig_empty.axes[0].series.is_empty());
}

#[test]
fn ridgeline_draws_back_to_front_with_increasing_zorder_and_medians() {
    let (g0, g1, g2) = sample_groups();
    let groups: [(&str, &[f64]); 3] = [("Jan", &g0), ("Feb", &g1), ("Mar", &g2)];
    let mut fig = FigureSpec::subplots(1, 1);
    let theme = fig.effective_theme();
    let cfg = RidgelineConfig {
        overlap: 1.5,
        show_medians: true,
        colormap: Some("Viridis".to_string()),
        ..RidgelineConfig::default()
    };

    apply_ridgeline(&mut fig.axes[0], &groups, &cfg, &theme);
    fig.validate().expect("ridgeline figure must validate");

    let ax = &fig.axes[0];
    // Back-to-front: Jan is at y=2.0 (drawn 1st), Feb at y=1.0 (2nd), Mar at y=0.0 (3rd)
    assert_eq!(ax.config.yticks.as_deref(), Some(&[2.0, 1.0, 0.0][..]));
    assert_eq!(
        ax.config.yticklabels.as_deref(),
        Some(&["Jan".to_string(), "Feb".to_string(), "Mar".to_string()][..])
    );

    // Verify polygon insertion order is strictly descending baseline (top -> bottom)
    let poly_bases: Vec<f64> = ax
        .patches
        .iter()
        .filter_map(|p| match p {
            PatchSpec::Polygon { points, .. } => Some(points[0][1]),
            _ => None,
        })
        .collect();
    assert_eq!(poly_bases, vec![2.0, 1.0, 0.0]);

    // Verify median tick rects were emitted (1 per group)
    let rect_count = ax
        .patches
        .iter()
        .filter(|p| matches!(p, PatchSpec::Rect { .. }))
        .count();
    assert_eq!(rect_count, 3);

    // Verify series zorder is strictly increasing back-to-front
    let zorders: Vec<i32> = ax
        .series
        .iter()
        .map(|s| match s {
            SeriesSpec::Line { zorder, .. } => *zorder,
            _ => panic!("expected Line series in ridgeline"),
        })
        .collect();
    assert_eq!(zorders.len(), 6); // 3 contours + 3 median lines
    assert!(zorders.windows(2).all(|w| w[1] > w[0]));

    // Verify colormap produced distinct colors across groups
    let poly_colors: Vec<Color> = ax
        .patches
        .iter()
        .filter_map(|p| match p {
            PatchSpec::Polygon { facecolor, .. } => Some(*facecolor),
            _ => None,
        })
        .collect();
    assert_ne!(poly_colors[0], poly_colors[1]);
    assert_ne!(poly_colors[1], poly_colors[2]);
}

#[test]
fn ridgeline_custom_bandwidth_and_global_normalization() {
    let (g0, g1, _) = sample_groups();
    let groups: [(&str, &[f64]); 2] = [("Narrow", &g0), ("Wide", &g1)];
    let mut fig = FigureSpec::subplots(1, 1);
    let theme = fig.effective_theme();
    let cfg = RidgelineConfig {
        overlap: 1.8,
        bandwidth: Some(0.45),
        normalize_each: false,
        show_medians: false,
        ..RidgelineConfig::default()
    };

    apply_ridgeline(&mut fig.axes[0], &groups, &cfg, &theme);
    fig.validate()
        .expect("custom-bandwidth ridgeline must validate");

    let ax = &fig.axes[0];
    assert_eq!(ax.patches.len(), 2);
    assert_eq!(ax.series.len(), 2);
    let (xlo, xhi) = ax.config.xlim.expect("xlim set");
    assert!(xlo < xhi);
    let (ylo, yhi) = ax.config.ylim.expect("ylim set");
    assert!(ylo < 0.0 && yhi > 2.8);
}
