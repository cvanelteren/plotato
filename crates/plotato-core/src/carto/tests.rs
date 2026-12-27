use super::*;
use crate::spec::{AxesProjection, BasemapPreset, FigureSpec, PatchSpec, SeriesSpec};
use plotato_geo::GeoProjection;
use plotato_style::Theme;

fn make_geo_fig(
    proj: GeoProjection,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
) -> FigureSpec {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].projection = AxesProjection::Geo {
        projection: proj,
        show_coastlines: true,
        show_graticules: true,
        ocean_color: None,
        land_color: None,
        show_borders: false,
        show_rivers: false,
        center_lon: 0.0,
        lonlim,
        latlim,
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
        lon_label_sides: None,
        lat_label_sides: None,
        rotate_labels: false,
        lon_lines: None,
        lat_lines: None,
    };
    fig
}

#[test]
fn apply_great_circle_splits_trans_pacific_and_emits_arrow_and_endpoints() {
    let theme = Theme::default();
    let mut fig = make_geo_fig(GeoProjection::Robinson, None, None);
    let cfg = GreatCircleConfig {
        label: Some("TYO -> SFO".to_string()),
        arrows: 2,
        show_endpoints: true,
        ..GreatCircleConfig::default()
    };

    let dist_km =
        apply_great_circle(&mut fig.axes[0], 139.7, 35.7, -122.4, 37.8, &cfg, &theme).unwrap();
    assert!(
        (dist_km - 8280.0).abs() < 40.0,
        "expected Tokyo->SF ~8280 km, got {dist_km}"
    );
    assert!(fig.validate().is_ok());

    let lines: Vec<&SeriesSpec> = fig.axes[0]
        .series
        .iter()
        .filter(|s| matches!(s, SeriesSpec::Line { .. }))
        .collect();
    assert_eq!(
        lines.len(),
        2,
        "trans-Pacific geodesic should split into 2 line segments"
    );

    // Legend label attached only to first segment
    let labels: Vec<Option<&str>> = lines
        .iter()
        .map(|s| match s {
            SeriesSpec::Line { label, .. } => label.as_deref(),
            _ => None,
        })
        .collect();
    assert_eq!(labels, vec![Some("TYO -> SFO"), None]);

    // Every line segment has no antimeridian jump > 180°
    for s in lines {
        if let SeriesSpec::Line { x, .. } = s {
            for w in x.windows(2) {
                assert!((w[1] - w[0]).abs() < 180.0);
            }
        }
    }

    // 2 shaftless directional arrows
    assert_eq!(fig.axes[0].patches.len(), 2);
    for p in &fig.axes[0].patches {
        match p {
            PatchSpec::Arrow { linewidth, .. } => assert_eq!(*linewidth, 0.0),
            other => panic!("expected shaftless PatchSpec::Arrow, got {other:?}"),
        }
    }

    // 1 endpoint scatter series with 2 points
    let scatters: Vec<&SeriesSpec> = fig.axes[0]
        .series
        .iter()
        .filter(|s| matches!(s, SeriesSpec::Scatter { .. }))
        .collect();
    assert_eq!(scatters.len(), 1);
}

#[test]
fn apply_tissot_emits_projected_polygons_and_handles_antimeridian_and_ortho() {
    let theme = Theme::default();
    let mut fig = make_geo_fig(GeoProjection::Mercator, None, None);
    let lons = [-120.0, 0.0, 120.0, 180.0];
    let lats = [0.0, 30.0, 60.0, 0.0];
    let cfg = TissotConfig::default();

    let count = apply_tissot(&mut fig.axes[0], &lons, &lats, 500.0, &cfg, &theme).unwrap();
    // 3 interior circles + 1 antimeridian circle split into 2 halves = 5 polygons
    assert_eq!(count, 5);
    assert_eq!(fig.axes[0].patches.len(), 5);
    assert!(fig.validate().is_ok());
    for p in &fig.axes[0].patches {
        match p {
            PatchSpec::Polygon { points, .. } => {
                assert!(points.len() >= 3);
                for w in points.windows(2) {
                    assert!(
                        (w[1][0] - w[0][0]).abs() < 180.0,
                        "Tissot polygon should not streak across antimeridian"
                    );
                }
            }
            other => panic!("expected PatchSpec::Polygon, got {other:?}"),
        }
    }

    // Back-hemisphere circle on Orthographic is skipped cleanly
    let mut ortho_fig = make_geo_fig(
        GeoProjection::Orthographic {
            center_lon: 0.0,
            center_lat: 0.0,
        },
        None,
        None,
    );
    let ortho_count = apply_tissot(
        &mut ortho_fig.axes[0],
        &[0.0, 180.0],
        &[0.0, 0.0],
        400.0,
        &cfg,
        &theme,
    )
    .unwrap();
    assert_eq!(ortho_count, 1);
}

#[test]
fn apply_north_arrow_creates_two_tone_compass_overlay_and_adapts_contrast() {
    let theme = Theme::default();
    let mut fig = make_geo_fig(GeoProjection::PlateCarree, None, None);
    fig.axes[0].apply_basemap(BasemapPreset::Dark);

    apply_north_arrow(&mut fig.axes[0], &NorthArrowConfig::default(), &theme).unwrap();
    assert!(fig.validate().is_ok());
    assert_eq!(fig.axes[0].insets.len(), 1);

    let ins = &fig.axes[0].insets[0];
    assert!(!ins.indicate_zoom);
    assert_eq!(ins.axes.config.aspect, Some(1.0));
    assert_eq!(
        ins.axes.patches.len(),
        2,
        "two-tone left/right compass halves"
    );
    assert_eq!(ins.axes.annotations.len(), 1);
    assert_eq!(ins.axes.annotations[0].text, "N");
    assert!(ins.axes.annotations[0].in_axes_fraction);

    // On Dark basemap, primary compass half should be light/high-contrast
    if let PatchSpec::Polygon { facecolor, .. } = &ins.axes.patches[0] {
        let lum = 0.2126 * facecolor.r + 0.7152 * facecolor.g + 0.0722 * facecolor.b;
        assert!(
            lum > 0.7,
            "expected high-contrast light ink on Dark basemap, lum={lum}"
        );
    } else {
        panic!("expected PatchSpec::Polygon");
    }
}

#[test]
fn apply_geo_scalebar_computes_nice_geodesic_lengths_for_km_and_miles() {
    let theme = Theme::default();

    // Regional Europe map (~40° lon span at 50°N -> width ≈ 2860 km; 22% ≈ 630 km -> 500 km)
    let mut europe = make_geo_fig(
        GeoProjection::PlateCarree,
        Some((-10.0, 30.0)),
        Some((35.0, 65.0)),
    );
    let len_km =
        apply_geo_scalebar(&mut europe.axes[0], &GeoScalebarConfig::default(), &theme).unwrap();
    assert_eq!(len_km, 500.0);
    assert!(europe.validate().is_ok());
    assert_eq!(europe.axes[0].insets.len(), 1);
    let ins = &europe.axes[0].insets[0];
    assert_eq!(ins.axes.patches.len(), 4, "default 4 alternating segments");
    assert!(
        ins.axes.annotations.iter().any(|a| a.text == "500 km"),
        "expected '500 km' label in {:?}",
        ins.axes.annotations
    );

    // Regional US map in miles (~60° lon span at 38°N -> ~5250 km ≈ 3260 mi; 22% ≈ 717 mi -> 500 or 1000 mi)
    let mut us = make_geo_fig(
        GeoProjection::LambertConformal {
            center_lon: -96.0,
            center_lat: 38.0,
            std_parallels: (33.0, 45.0),
        },
        Some((-125.0, -65.0)),
        Some((24.0, 50.0)),
    );
    let mi_cfg = GeoScalebarConfig {
        unit: ScalebarUnit::Miles,
        ..GeoScalebarConfig::default()
    };
    let len_mi = apply_geo_scalebar(&mut us.axes[0], &mi_cfg, &theme).unwrap();
    assert!(
        [500.0, 1000.0].contains(&len_mi),
        "expected clean US mile scalebar (500 or 1000 mi), got {len_mi}"
    );
    assert!(us.validate().is_ok());
    assert!(
        us.axes[0].insets[0]
            .axes
            .annotations
            .iter()
            .any(|a| a.text.ends_with(" mi"))
    );

    // Combined north arrow + scalebar on same axes produces unique inset IDs and validates
    apply_north_arrow(&mut europe.axes[0], &NorthArrowConfig::default(), &theme).unwrap();
    assert_eq!(europe.axes[0].insets.len(), 2);
    assert!(europe.validate().is_ok());
}
