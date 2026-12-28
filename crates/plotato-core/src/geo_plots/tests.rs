use super::*;
use crate::CoreError;
use crate::spec::{AxesSpec, GridCell, PatchSpec};
use plotato_style::{Color, Colormap, Theme};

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
fn country_choropleth_draws_all_bundled_countries_and_colors_matches() {
    let mut ax = test_axes();
    let theme = Theme::default();
    let cfg = ChoroplethConfig::default();

    let (vmin, vmax) = apply_country_choropleth(
        &mut ax,
        &[
            ("USA", 10.0),
            ("FRA", 25.0),
            ("NOR", 40.0),
            ("UK", 50.0),
            ("Holland", 30.0),
        ],
        &cfg,
        &theme,
    )
    .unwrap();

    assert_eq!(vmin, 10.0);
    assert_eq!(vmax, 50.0);

    let expected_rings: usize = plotato_geo::world_countries()
        .iter()
        .map(|c| c.rings.len())
        .sum();
    assert_eq!(ax.patches.len(), expected_rings);
    assert!(ax.patches.len() >= 177);

    let missing = Color::from_rgba8(0xe4, 0xe0, 0xd8, 255);
    let cmap = Colormap::by_name("Viridis").unwrap();
    let low_col = cmap.sample(0.0);
    let high_col = cmap.sample(1.0);

    let mut saw_missing = false;
    let mut saw_low = false;
    let mut saw_high = false;
    for patch in &ax.patches {
        if let PatchSpec::Polygon { facecolor, .. } = patch {
            if *facecolor == missing {
                saw_missing = true;
            }
            if *facecolor == low_col {
                saw_low = true;
            }
            if *facecolor == high_col {
                saw_high = true;
            }
        }
    }
    assert!(saw_missing, "unmatched countries should use missing_color");
    assert!(saw_low, "minimum country should map to cmap(0.0)");
    assert!(saw_high, "maximum country should map to cmap(1.0)");
}

#[test]
fn dark_theme_uses_dark_missing_color() {
    let mut ax = test_axes();
    let theme = Theme::dark();
    let cfg = ChoroplethConfig::default();
    let (vmin, vmax) = apply_country_choropleth(&mut ax, &[], &cfg, &theme).unwrap();
    assert_eq!((vmin, vmax), (0.0, 1.0));
    let expected_dark_missing = Color::from_rgba8(0x2b, 0x31, 0x3c, 255);
    for patch in &ax.patches {
        match patch {
            PatchSpec::Polygon { facecolor, .. } => {
                assert_eq!(*facecolor, expected_dark_missing);
            }
            other => panic!("unexpected patch variant: {other:?}"),
        }
    }
}

#[test]
fn geojson_choropleth_handles_values_nan_and_missing_properties() {
    let mut ax = test_axes();
    let theme = Theme::default();
    let cfg = ChoroplethConfig {
        colormap: "Plasma".to_string(),
        ..ChoroplethConfig::default()
    };
    let geojson = r#"{
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"score": 100.0},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[-10, 40], [0, 40], [0, 50], [-10, 50], [-10, 40]]]
                }
            },
            {
                "type": "Feature",
                "properties": {"score": 200.0},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[0, 40], [10, 40], [10, 50], [0, 50], [0, 40]]]
                }
            },
            {
                "type": "Feature",
                "properties": {"score": null},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[10, 40], [20, 40], [20, 50], [10, 50], [10, 40]]]
                }
            }
        ]
    }"#;

    let (vmin, vmax) = apply_geojson_choropleth(&mut ax, geojson, "score", &cfg, &theme).unwrap();
    assert_eq!((vmin, vmax), (100.0, 200.0));
    assert_eq!(ax.patches.len(), 3);

    let missing = Color::from_rgba8(0xe4, 0xe0, 0xd8, 255);
    let plasma = Colormap::by_name("Plasma").unwrap();
    match &ax.patches[0] {
        PatchSpec::Polygon { facecolor, .. } => assert_eq!(*facecolor, plasma.sample(0.0)),
        _ => panic!("expected Polygon"),
    }
    match &ax.patches[1] {
        PatchSpec::Polygon { facecolor, .. } => assert_eq!(*facecolor, plasma.sample(1.0)),
        _ => panic!("expected Polygon"),
    }
    match &ax.patches[2] {
        PatchSpec::Polygon { facecolor, .. } => assert_eq!(*facecolor, missing),
        _ => panic!("expected Polygon"),
    }
}

#[test]
fn antimeridian_crossing_ring_splits_cleanly_without_wrap_streaks() {
    let fiji_box = vec![
        (175.0, -18.0),
        (-175.0, -18.0),
        (-175.0, -16.0),
        (175.0, -16.0),
    ];
    let pieces = split_antimeridian_ring(&fiji_box);
    assert_eq!(pieces.len(), 2, "expected east and west split pieces");
    for piece in &pieces {
        assert!(piece.len() >= 3);
        for w in piece.windows(2) {
            assert!(
                (w[1].0 - w[0].0).abs() <= 10.0,
                "unexpected horizontal jump in split piece: {:?} -> {:?}",
                w[0],
                w[1]
            );
        }
    }
}

#[test]
fn empty_and_mismatched_inputs_behave_cleanly() {
    let mut ax = test_axes();
    let theme = Theme::default();
    let cfg = ChoroplethConfig::default();

    // Empty input succeeds with default bounds and emits zero patches.
    let (vmin, vmax) = apply_choropleth(&mut ax, &[], &[], &cfg, &theme).unwrap();
    assert_eq!((vmin, vmax), (0.0, 1.0));
    assert!(ax.patches.is_empty());

    // Mismatched lengths return DataLengthMismatch error.
    let err = apply_choropleth(&mut ax, &[vec![]], &[], &cfg, &theme).unwrap_err();
    assert!(matches!(err, CoreError::DataLengthMismatch(_)));

    // All-NaN values use missing_color without failing.
    let ring = vec![vec![(0.0, 0.0), (5.0, 0.0), (5.0, 5.0)]];
    let (vmin, vmax) = apply_choropleth(&mut ax, &[ring], &[f64::NAN], &cfg, &theme).unwrap();
    assert_eq!((vmin, vmax), (0.0, 1.0));
    assert_eq!(ax.patches.len(), 1);
}
