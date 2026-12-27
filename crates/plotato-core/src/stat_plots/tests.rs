use super::*;
use crate::CoreError;
use crate::spec::{AxesSpec, FigureSpec, GridCell, PatchSpec, SeriesSpec};
use plotato_style::{LineStyle, MarkerShape, Theme, measure_text_size_for_family};

fn fresh_axes() -> AxesSpec {
    AxesSpec::new(
        0,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    )
}

#[test]
fn acklam_norm_ppf_matches_known_z_scores_and_edges() {
    let cases: &[(f64, f64)] = &[
        (0.5, 0.0),
        (0.841_344_746_068_542_9, 1.0),
        (0.158_655_253_931_457_07, -1.0),
        (0.975, 1.959_963_984_540_054),
        (0.025, -1.959_963_984_540_054),
        (0.995, 2.575_829_303_548_900_4),
        (0.005, -2.575_829_303_548_900_4),
        (0.999, 3.090_232_306_167_813),
        (0.001, -3.090_232_306_167_813),
        (0.999_999, 4.753_424_308_822_899),
        (1.0e-6, -4.753_424_308_822_899),
        (0.75, 0.674_489_750_196_081_7),
        (0.25, -0.674_489_750_196_081_7),
    ];
    for &(p, expected) in cases {
        let got = norm_ppf(p);
        assert!(
            (got - expected).abs() < 1e-8,
            "norm_ppf({p}) = {got}, expected {expected}"
        );
    }

    // Exact antisymmetry around 0.5
    for p in [0.0005, 0.01, 0.02425, 0.1, 0.33, 0.49] {
        let a = norm_ppf(p);
        let b = norm_ppf(1.0 - p);
        assert!(
            (a + b).abs() < 1e-12,
            "symmetry failed at p={p}: {a} vs {b}"
        );
    }

    // Edge cases
    assert!(norm_ppf(0.0).is_infinite() && norm_ppf(0.0).is_sign_negative());
    assert!(norm_ppf(1.0).is_infinite() && norm_ppf(1.0).is_sign_positive());
    assert!(norm_ppf(-0.1).is_nan());
    assert!(norm_ppf(1.1).is_nan());
    assert!(norm_ppf(f64::NAN).is_nan());

    // PDF sanity at z = 0 and z = 1
    assert!((norm_pdf(0.0) - 0.398_942_280_401_432_7).abs() < 1e-12);
    assert!((norm_pdf(1.0) - 0.241_970_724_519_143_37).abs() < 1e-12);
}

#[test]
fn volcano_partitions_up_down_ns_thresholds_and_top_labels() {
    let mut ax = fresh_axes();
    let theme = Theme::ultraplot();
    let fc = [-2.8, -1.5, -0.4, 0.2, 1.4, 3.1, f64::NAN, 2.0];
    let pvals = [1e-9, 0.01, 0.001, 0.8, 0.02, 0.0, 0.01, 0.5];
    let names = [
        "GENE_D1", "GENE_D2", "MID1", "MID2", "GENE_U2", "GENE_U1", "BAD", "NS_FC",
    ];

    let cfg = VolcanoConfig {
        fc_thresh: 1.0,
        p_thresh: 0.05,
        top_n_labels: 3,
        ..VolcanoConfig::default()
    };
    apply_volcano(&mut ax, &fc, &pvals, Some(&names), &cfg, &theme).unwrap();

    // 3 scatter series: NS, Down, Up
    assert_eq!(ax.series.len(), 3);
    let counts: Vec<(&str, usize)> = ax
        .series
        .iter()
        .map(|s| match s {
            SeriesSpec::Scatter { x, label, .. } => (label.as_deref().unwrap_or(""), x.len()),
            other => panic!("expected Scatter, got {other:?}"),
        })
        .collect();
    // Finite points:
    //   Up: (1.4, 0.02), (3.1, 0.0 -> clamped 1e-300) => 2
    //   Down: (-2.8, 1e-9), (-1.5, 0.01) => 2
    //   NS: (-0.4, 0.001), (0.2, 0.8), (2.0, 0.5) => 3
    assert_eq!(counts, vec![("NS", 3), ("Down", 2), ("Up", 2)]);

    // Up series should have p=0.0 clamped safely to -log10(1e-300) = 300.0
    if let SeriesSpec::Scatter { y, .. } = &ax.series[2] {
        assert!(y.iter().all(|v| v.is_finite()));
        assert!((y[1] - 300.0).abs() < 1e-9);
    }

    // 1 HLine + 2 VLines for thresholds
    assert_eq!(ax.patches.len(), 3);
    assert!(matches!(ax.patches[0], PatchSpec::HLine { .. }));
    assert!(matches!(ax.patches[1], PatchSpec::VLine { .. }));
    assert!(matches!(ax.patches[2], PatchSpec::VLine { .. }));

    // Top-3 ranked significant gene annotations: GENE_U1 (p=0), GENE_D1 (1e-9), GENE_D2 (0.01)
    assert_eq!(ax.annotations.len(), 3);
    assert_eq!(ax.annotations[0].text, "GENE_U1");
    assert_eq!(ax.annotations[1].text, "GENE_D1");
    assert_eq!(ax.annotations[2].text, "GENE_D2");

    // Automatic legend entries for all 3 groups + clean default axis labels
    assert_eq!(ax.auto_legend_entries().len(), 3);
    assert_eq!(ax.config.xlabel.as_deref(), Some("log2 Fold Change"));
    assert_eq!(ax.config.ylabel.as_deref(), Some("-log10(p-value)"));
    assert!(ax.validate().is_ok());

    // Length mismatch rejected
    let mut ax_err = fresh_axes();
    assert!(matches!(
        apply_volcano(&mut ax_err, &[1.0, 2.0], &[0.05], None, &cfg, &theme),
        Err(CoreError::DataLengthMismatch(_))
    ));
}

#[test]
fn forest_emits_whiskers_weight_squares_pooled_diamond_and_ci_text() {
    let mut ax = fresh_axes();
    let theme = Theme::ultraplot();
    let entries = vec![
        ForestEntry::new("Smith 2021", 1.42, 1.10, 1.74).with_weight(12.0),
        ForestEntry::new("Patel 2022", 1.18, 0.92, 1.51).with_weight(28.0),
        ForestEntry::new("Chen 2023", 1.65, 1.20, 2.25).with_weight(8.0),
    ];
    let cfg = ForestConfig {
        null_value: 1.0,
        show_pooled: true,
        pooled_label: "Fixed-Effect Overall".to_string(),
        ..ForestConfig::default()
    };
    apply_forest(&mut ax, &entries, &cfg, &theme).unwrap();

    // 3 study ErrorBar whiskers + 1 Square Scatter series = 4 series
    assert_eq!(ax.series.len(), 4);
    assert!(matches!(ax.series[0], SeriesSpec::ErrorBar { .. }));
    match &ax.series[3] {
        SeriesSpec::Scatter {
            marker, sizes, x, ..
        } => {
            assert_eq!(*marker, MarkerShape::Square);
            assert_eq!(x.len(), 3);
            assert_eq!(sizes.len(), 3);
            // Patel 2022 has highest weight (28.0) -> largest square; Chen (8.0) -> smallest
            assert!(sizes[1] > sizes[0] && sizes[0] > sizes[2]);
        }
        other => panic!("expected square Scatter, got {other:?}"),
    }

    // Patches: VLine (null=1.0) + separator HLine + pooled Polygon diamond
    assert_eq!(ax.patches.len(), 3);
    assert!(matches!(
        ax.patches[0],
        PatchSpec::VLine { x, .. } if (x - 1.0).abs() < 1e-12
    ));
    assert!(matches!(ax.patches[1], PatchSpec::HLine { .. }));
    assert!(matches!(
        &ax.patches[2],
        PatchSpec::Polygon { points, .. } if points.len() == 4
    ));

    // 4 y-axis study + pooled labels and 4 right-aligned CI text annotations
    assert_eq!(
        ax.config.yticklabels.as_deref(),
        Some(
            [
                "Smith 2021".to_string(),
                "Patel 2022".to_string(),
                "Chen 2023".to_string(),
                "Fixed-Effect Overall".to_string(),
            ]
            .as_slice()
        )
    );
    assert_eq!(ax.annotations.len(), 4);
    assert_eq!(ax.annotations[0].text, "1.42 [1.10, 1.74]");
    assert_eq!(ax.annotations[0].align, TextAlign::Right);
    assert!(ax.validate().is_ok());
}

#[test]
fn forest_narrow_subplot_ci_text_clears_long_upper_whisker_and_symbol() {
    let mut ax = fresh_axes();
    let theme = Theme::ultraplot();
    // Long upper whisker on Study C plus wide 3-decimal negative CI strings.
    let entries = vec![
        ForestEntry::new("Study A", -1.250, -2.410, -0.090).with_weight(10.0),
        ForestEntry::new("Study B", 0.340, -0.820, 1.500).with_weight(35.0),
        ForestEntry::new("Study C", 1.850, 0.250, 4.950).with_weight(18.0),
    ];
    let cfg = ForestConfig {
        null_value: 0.0,
        decimals: 3,
        show_pooled: true,
        max_marker_size: 144.0, // half-width = 6.0 pt
        fontsize: 8.5,
        ..ForestConfig::default()
    };
    apply_forest(&mut ax, &entries, &cfg, &theme).unwrap();

    let (x0, x1) = ax.config.xlim.expect("apply_forest must set xlim");
    let total_span = x1 - x0;
    assert!(total_span > 0.0);

    let max_upper_whisker = 4.950_f64;
    let max_symbol_half_pt = 0.5 * 144.0_f64.sqrt() + 0.3;

    // Verify zero horizontal collision even on a narrow 180 pt (~2.5 in) subplot.
    let narrow_plot_width_pt = 180.0_f64;
    let whisker_right_pt =
        ((max_upper_whisker - x0) / total_span) * narrow_plot_width_pt + max_symbol_half_pt;

    for ann in &ax.annotations {
        assert_eq!(ann.align, TextAlign::Right);
        let anchor_pt = ((ann.x - x0) / total_span) * narrow_plot_width_pt;
        let text_w_pt = measure_text_size_for_family(
            &ann.text,
            cfg.fontsize,
            false,
            theme.primary_font_family(),
        )
        .0;
        let text_left_pt = anchor_pt - text_w_pt;
        assert!(
            text_left_pt > whisker_right_pt,
            "CI text {:?} (left={text_left_pt:.2} pt) overlaps upper whisker+symbol ({whisker_right_pt:.2} pt) on {narrow_plot_width_pt} pt subplot",
            ann.text
        );
        assert!(
            anchor_pt <= narrow_plot_width_pt,
            "CI text anchor ({anchor_pt:.2} pt) must stay inside right spine ({narrow_plot_width_pt} pt)"
        );
    }
    assert!(ax.validate().is_ok());
}

#[test]
fn qqplot_emits_envelope_reference_line_and_sorted_quantiles() {
    let mut ax = fresh_axes();
    let theme = Theme::ultraplot();
    // Construct exact normal quantiles of N(5.0, 2.0^2)
    let n = 40usize;
    let samples: Vec<f64> = (0..n)
        .map(|i| {
            let p = (i as f64 + 0.5) / (n as f64);
            5.0 + 2.0 * norm_ppf(p)
        })
        .rev() // unsorted input to verify sorting
        .collect();

    apply_qqplot(&mut ax, &samples, &QqPlotConfig::default(), &theme).unwrap();

    // FillBetween (CI) + Line (Reference) + Scatter (Sample)
    assert_eq!(ax.series.len(), 3);
    match &ax.series[0] {
        SeriesSpec::FillBetween { x, y1, y2, .. } => {
            assert_eq!(x.len(), n);
            for i in 0..n {
                assert!(y1[i] < y2[i], "CI band must have y1 < y2 at {i}");
            }
        }
        other => panic!("expected FillBetween, got {other:?}"),
    }
    match &ax.series[1] {
        SeriesSpec::Line { x, y, .. } => {
            assert_eq!(x.len(), 2);
            let fitted_slope = (y[1] - y[0]) / (x[1] - x[0]);
            let fitted_intercept = y[0] - fitted_slope * x[0];
            assert!(
                (fitted_slope - 2.0).abs() < 0.08,
                "expected slope ~2.0, got {fitted_slope}"
            );
            assert!(
                (fitted_intercept - 5.0).abs() < 0.08,
                "expected intercept ~5.0, got {fitted_intercept}"
            );
        }
        other => panic!("expected Line, got {other:?}"),
    }
    match &ax.series[2] {
        SeriesSpec::Scatter { x, y, .. } => {
            assert_eq!(x.len(), n);
            assert!(y.windows(2).all(|w| w[0] <= w[1]));
        }
        other => panic!("expected Scatter, got {other:?}"),
    }

    assert_eq!(ax.config.xlabel.as_deref(), Some("Theoretical Quantiles"));
    assert_eq!(ax.config.ylabel.as_deref(), Some("Sample Quantiles"));
    assert!(ax.validate().is_ok());

    // Fewer than 2 finite samples returns error
    let mut ax_small = fresh_axes();
    assert!(
        apply_qqplot(
            &mut ax_small,
            &[1.0, f64::NAN],
            &QqPlotConfig::default(),
            &theme
        )
        .is_err()
    );
}

#[test]
fn bland_altman_computes_bias_loa_band_and_annotations() {
    let mut ax = fresh_axes();
    let theme = Theme::ultraplot();
    let m1 = [10.2, 12.5, 14.1, 16.0, 18.4, 20.1, 22.3, 24.0];
    let m2 = [9.8, 12.0, 14.3, 15.2, 17.9, 19.6, 21.5, 23.4];

    apply_bland_altman(&mut ax, &m1, &m2, &BlandAltmanConfig::default(), &theme).unwrap();

    let diffs: Vec<f64> = m1.iter().zip(m2.iter()).map(|(a, b)| a - b).collect();
    let expected_bias = diffs.iter().sum::<f64>() / (diffs.len() as f64);
    let expected_sd = (diffs
        .iter()
        .map(|d| (d - expected_bias).powi(2))
        .sum::<f64>()
        / ((diffs.len() - 1) as f64))
        .sqrt();
    let expected_upper = expected_bias + 1.96 * expected_sd;
    let expected_lower = expected_bias - 1.96 * expected_sd;

    // 1 HSpan + 3 HLines (mean, +1.96 SD, -1.96 SD)
    assert_eq!(ax.patches.len(), 4);
    match &ax.patches[0] {
        PatchSpec::HSpan { ymin, ymax, .. } => {
            assert!((*ymin - expected_lower).abs() < 1e-12);
            assert!((*ymax - expected_upper).abs() < 1e-12);
        }
        other => panic!("expected HSpan, got {other:?}"),
    }
    match &ax.patches[1] {
        PatchSpec::HLine { y, linestyle, .. } => {
            assert!((*y - expected_bias).abs() < 1e-12);
            assert_eq!(*linestyle, LineStyle::Solid);
        }
        other => panic!("expected solid mean HLine, got {other:?}"),
    }
    match &ax.patches[2] {
        PatchSpec::HLine { y, linestyle, .. } => {
            assert!((*y - expected_upper).abs() < 1e-12);
            assert_eq!(*linestyle, LineStyle::Dashed);
        }
        other => panic!("expected dashed upper LOA HLine, got {other:?}"),
    }
    match &ax.patches[3] {
        PatchSpec::HLine { y, linestyle, .. } => {
            assert!((*y - expected_lower).abs() < 1e-12);
            assert_eq!(*linestyle, LineStyle::Dashed);
        }
        other => panic!("expected dashed lower LOA HLine, got {other:?}"),
    }

    // 1 scatter series with paired (mean, diff)
    assert_eq!(ax.series.len(), 1);
    match &ax.series[0] {
        SeriesSpec::Scatter { x, y, .. } => {
            assert_eq!(x.len(), m1.len());
            assert!((x[0] - 10.0).abs() < 1e-12);
            assert!((y[0] - 0.4).abs() < 1e-12);
        }
        other => panic!("expected Scatter, got {other:?}"),
    }

    // 3 right-edge numeric annotations
    assert_eq!(ax.annotations.len(), 3);
    assert!(ax.annotations[0].text.starts_with("Mean:"));
    assert!(ax.annotations[1].text.starts_with("+1.96 SD:"));
    assert!(ax.annotations[2].text.starts_with("-1.96 SD:"));
    assert!(ax.validate().is_ok());

    // FigureSpec JSON round-trip check
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0] = ax;
    let json = fig.to_json().unwrap();
    let decoded = FigureSpec::from_json(&json).unwrap();
    assert!(decoded.validate().is_ok());
    assert_eq!(decoded.axes[0].series.len(), 1);
    assert_eq!(decoded.axes[0].patches.len(), 4);
    assert_eq!(decoded.axes[0].annotations.len(), 3);
}
