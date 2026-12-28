use super::*;
use crate::spec::{AxesSpec, GridCell};
use plotato_geo::NaturalEarthResolution;
use plotato_style::Theme;

fn test_axes() -> AxesSpec {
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
fn bivariate_3x3_and_4x4_binning_and_legends() {
    let xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, f64::NAN];
    let ys = [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 5.0];

    let (xe, ye, bins) = compute_bivariate_bins(&xs, &ys, 3, &BivariateBinning::Quantile).unwrap();
    assert_eq!(xe.len(), 4);
    assert_eq!(ye.len(), 4);
    assert_eq!(bins[0], Some((0, 2)));
    assert_eq!(bins[4], Some((1, 1)));
    assert_eq!(bins[8], Some((2, 0)));
    assert_eq!(bins[9], None);

    // Equal binning on 4x4
    let (xe4, ye4, bins4) =
        compute_bivariate_bins(&xs[..9], &ys[..9], 4, &BivariateBinning::Equal).unwrap();
    assert_eq!(xe4.len(), 5);
    assert_eq!(ye4.len(), 5);
    assert_eq!(bins4[0], Some((0, 3)));
    assert_eq!(bins4[8], Some((3, 0)));

    // Manual binning
    let manual = BivariateBinning::Manual {
        x_breaks: vec![3.0, 6.0],
        y_breaks: vec![3.0, 6.0],
    };
    let (_, _, mbins) = compute_bivariate_bins(&xs[..9], &ys[..9], 3, &manual).unwrap();
    assert_eq!(mbins[0], Some((0, 2)));
    assert_eq!(mbins[4], Some((1, 1)));
    assert_eq!(mbins[8], Some((2, 0)));
}

#[test]
fn bivariate_choropleth_emits_polygons_and_diamond_square_legends() {
    let mut ax = test_axes();
    let theme = Theme::default();
    let cfg = BivariateChoroplethConfig {
        n_bins: 4,
        palette: BivariatePalette::JoshuaTealPurple,
        legend_shape: BivariateLegendShape::Diamond,
        x_label: "Income".to_string(),
        y_label: "Education".to_string(),
        ..BivariateChoroplethConfig::default()
    };
    let res = apply_country_bivariate_choropleth(
        &mut ax,
        &[
            ("USA", 80.0, 90.0),
            ("FRA", 70.0, 75.0),
            ("BRA", 40.0, 50.0),
            ("JPN", 85.0, 88.0),
            ("IND", 25.0, 35.0),
        ],
        &cfg,
        &theme,
        NaturalEarthResolution::Res110m,
        None,
    )
    .unwrap();
    assert_eq!(res.n_bins, 4);
    assert_eq!(res.palette_hex.len(), 4);
    assert_eq!(res.palette_hex[0].len(), 4);
    assert_eq!(ax.insets.len(), 1);
    // 4x4 cells + 1 outer border + 2 arrows = 19 patches
    assert_eq!(ax.insets[0].axes.patches.len(), 19);
    assert_eq!(ax.insets[0].axes.annotations.len(), 2);
}
