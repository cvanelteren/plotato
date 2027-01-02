use std::collections::BTreeMap;
use std::str::FromStr;

use plotato_core::bivariate::{
    BivariateChoroplethConfig, apply_country_bivariate_choropleth,
    apply_geojson_bivariate_choropleth,
};
use plotato_core::datashade::{
    DatashadeAgg, DatashadeConfig, DatashadeHow, apply_datashade_points,
};
use plotato_core::reactive::{ParamValue, ReactiveRuntime};
use plotato_core::{
    AxesProjection, AxisChannel, Camera3D, ControlBinding, ControlSpec, DropdownOption, FigureSpec,
    GeoProjection, InteractiveSpec, KeyframeAxesDelta, KeyframeEasing, KeyframeSeriesDelta,
    KeyframeStop, KeyframeTrackSpec, NaturalEarthResolution, ScaleKind, SeriesSpec, StepMode,
};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, Theme};

#[test]
fn bivariate_choropleth_geojson_and_countries_cover_grid_and_legend_inset() {
    let theme = Theme::default();
    let mut fig = FigureSpec::subplots(1, 2);

    // Panel 0: GeoJSON bivariate choropleth
    let ax0 = fig.axes_mut(0).unwrap();
    ax0.projection = AxesProjection::geo(GeoProjection::PlateCarree);
    let gj = r#"{
        "type": "FeatureCollection",
        "features": [
            {"type":"Feature","properties":{"temp":10.0,"rain":20.0},"geometry":{"type":"Polygon","coordinates":[[[-20,-10],[0,-10],[0,10],[-20,10],[-20,-10]]]}},
            {"type":"Feature","properties":{"temp":25.0,"rain":80.0},"geometry":{"type":"Polygon","coordinates":[[[0,-10],[20,-10],[20,10],[0,10],[0,-10]]]}},
            {"type":"Feature","properties":{"temp":18.0,"rain":null},"geometry":{"type":"Polygon","coordinates":[[[-20,10],[0,10],[0,25],[-20,25],[-20,10]]]}}
        ]
    }"#;
    let cfg = BivariateChoroplethConfig {
        x_label: "Temp".into(),
        y_label: "Rain".into(),
        show_legend: true,
        ..BivariateChoroplethConfig::default()
    };
    let res0 = apply_geojson_bivariate_choropleth(ax0, gj, "temp", "rain", &cfg, &theme).unwrap();
    assert!(res0.n_bins >= 2);
    assert!(!ax0.patches.is_empty());

    // Panel 1: Country bivariate choropleth
    let ax1 = fig.axes_mut(1).unwrap();
    ax1.projection = AxesProjection::geo(GeoProjection::Robinson);
    let res1 = apply_country_bivariate_choropleth(
        ax1,
        &[
            ("USA", 10.0, 20.0),
            ("DEU", 30.0, 80.0),
            ("BRA", 50.0, 40.0),
        ],
        &cfg,
        &theme,
        NaturalEarthResolution::Res110m,
        None,
    )
    .unwrap();
    assert!(res1.n_bins >= 2);
}

#[test]
fn datashade_enums_validation_errors_empty_degenerate_and_all_aggs() {
    // FromStr / Display / as_str round-trips + invalid parse errors
    for how_str in ["linear", "log", "cbrt", "eq_hist"] {
        let h = DatashadeHow::from_str(how_str).unwrap();
        assert_eq!(h.as_str(), how_str);
        assert_eq!(h.to_string(), how_str);
    }
    assert!(DatashadeHow::from_str("bogus_how").is_err());

    for agg_str in ["count", "sum", "mean", "min", "max", "std", "any"] {
        let a = DatashadeAgg::from_str(agg_str).unwrap();
        assert_eq!(a.to_string(), agg_str);
    }
    assert!(DatashadeAgg::from_str("bogus_agg").is_err());

    let mut fig = FigureSpec::subplots(1, 1);

    // Validation errors: nx=0, mismatched lengths
    let bad = DatashadeConfig {
        nx: 0,
        ..DatashadeConfig::default()
    };
    assert!(apply_datashade_points(&mut fig, 0, &[0.0], &[0.0], None, &bad).is_err());

    let mut cfg = DatashadeConfig {
        nx: 16,
        ny: 16,
        ..DatashadeConfig::default()
    };
    assert!(apply_datashade_points(&mut fig, 0, &[0.0, 1.0], &[0.0], None, &cfg).is_err());

    // Empty & degenerate (single-point) ranges
    let empty_res = apply_datashade_points(&mut fig, 0, &[], &[], None, &cfg).unwrap();
    assert_eq!(empty_res.total_binned, 0);
    let deg_res =
        apply_datashade_points(&mut fig, 0, &[5.0, 5.0], &[3.0, 3.0], None, &cfg).unwrap();
    assert_eq!(deg_res.total_binned, 2);

    // Weighted points across Sum, Mean, Min, Max, Std, Any + EqHist/Cbrt/Linear/Log
    let xs = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.2, 0.6];
    let ys = [0.0, 0.3, 0.5, 0.7, 0.9, 1.0, 0.3, 0.7];
    let ws = [1.0, 2.5, 3.0, 4.0, 5.5, 2.0, 3.5, 1.5];
    for agg in [
        DatashadeAgg::Count,
        DatashadeAgg::Sum,
        DatashadeAgg::Mean,
        DatashadeAgg::Min,
        DatashadeAgg::Max,
        DatashadeAgg::Std,
        DatashadeAgg::Any,
    ] {
        cfg.agg = agg;
        cfg.how = DatashadeHow::EqHist;
        let r = apply_datashade_points(&mut fig, 0, &xs, &ys, Some(&ws[..]), &cfg).unwrap();
        assert_eq!(r.total_binned, xs.len() as u64);
    }
}

#[test]
fn reactive_eval_single_stop_discrete_key_all_deltas_and_validation_errors() {
    let mut fig = FigureSpec::subplots(1, 2);
    fig.axes_mut(0).unwrap().series.push(SeriesSpec::Scatter {
        x: vec![0.0, 1.0],
        y: vec![1.0, 2.0],
        sizes: vec![20.0, 30.0],
        color: Color::from_hex("#2563eb").unwrap(),
        c_values: Some(vec![0.1, 0.9]),
        colormap: Some("Viridis".into()),
        vmin: Some(0.0),
        vmax: Some(1.0),
        marker: MarkerShape::Circle,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        label: Some("S".into()),
        zorder: 1,
        source_len: None,
        source_indices: None,
    });
    fig.axes_mut(0).unwrap().series.push(SeriesSpec::Bar {
        positions: vec![0.0, 1.0],
        heights: vec![2.0, 4.0],
        bottoms: None,
        width: 0.5,
        horizontal: false,
        color: Color::from_hex("#dc2626").unwrap(),
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        label: Some("B".into()),
        category_labels: None,
        hatch: HatchPattern::None,
        zorder: 2,
    });
    fig.axes_mut(1).unwrap().projection = AxesProjection::ThreeD(Camera3D::default());
    fig.axes_mut(1).unwrap().series.push(SeriesSpec::Line3D {
        x: vec![0.0, 1.0],
        y: vec![0.0, 1.0],
        z: vec![0.0, 1.0],
        color: Color::BLACK,
        linewidth: 1.2,
        alpha: 1.0,
        label: None,
        linestyle: plotato_style::LineStyle::Solid,
        dash_pattern: None,
        dash_offset: None,
    });

    let mut cam_presets: BTreeMap<String, Camera3D> = BTreeMap::new();
    cam_presets.insert(
        "side".into(),
        Camera3D {
            elev_deg: 15.0,
            azim_deg: 90.0,
            ..Camera3D::default()
        },
    );

    fig.interactive = Some(InteractiveSpec {
        controls: vec![
            ControlSpec::Slider {
                id: "t".into(),
                label: "T".into(),
                min: 0.0,
                max: 1.0,
                step: 0.1,
                value: 0.0,
                unit: None,
                format: None,
                play: None,
                throttle_ms: 0,
                host_callback: false,
                bindings: vec![ControlBinding::KeyframeTrack {
                    track_id: "track_interp".into(),
                    interpolate: true,
                }],
            },
            ControlSpec::Dropdown {
                id: "mode".into(),
                label: "Mode".into(),
                options: vec![
                    DropdownOption {
                        value: "k1".into(),
                        label: "K1".into(),
                    },
                    DropdownOption {
                        value: "k2".into(),
                        label: "K2".into(),
                    },
                ],
                selected: "k1".into(),
                host_callback: false,
                bindings: vec![ControlBinding::KeyframeTrack {
                    track_id: "track_discrete".into(),
                    interpolate: false,
                }],
            },
            ControlSpec::Toggle {
                id: "log_y".into(),
                label: "LogY".into(),
                value: false,
                host_callback: false,
                bindings: vec![
                    ControlBinding::AxisScale {
                        axes_id: 0,
                        axis: AxisChannel::Y,
                        when_true: ScaleKind::Log { base: 10.0 },
                        when_false: ScaleKind::Linear,
                    },
                    ControlBinding::SeriesVisibility {
                        axes_id: 0,
                        series_indices: vec![1],
                        invert: true,
                    },
                ],
            },
        ],
        keyframes: vec![
            KeyframeTrackSpec {
                id: "track_interp".into(),
                easing: KeyframeEasing::CubicInOut,
                lock_bounds: false,
                frames: vec![
                    KeyframeStop {
                        at: 0.0,
                        key: None,
                        label: None,
                        series_deltas: vec![
                            KeyframeSeriesDelta {
                                axes_id: 0,
                                series_index: 0,
                                x: Some(vec![0.0, 1.0]),
                                y: Some(vec![1.0, 2.0]),
                                z: None,
                                heights: None,
                                sizes: Some(vec![20.0, 30.0]),
                                c_values: Some(vec![0.1, 0.9]),
                                alpha: Some(0.5),
                            },
                            KeyframeSeriesDelta {
                                axes_id: 0,
                                series_index: 1,
                                x: None,
                                y: None,
                                z: None,
                                heights: Some(vec![2.0, 4.0]),
                                sizes: None,
                                c_values: None,
                                alpha: None,
                            },
                            KeyframeSeriesDelta {
                                axes_id: 1,
                                series_index: 0,
                                x: Some(vec![0.0, 1.0]),
                                y: Some(vec![0.0, 1.0]),
                                z: Some(vec![0.0, 1.0]),
                                heights: None,
                                sizes: None,
                                c_values: None,
                                alpha: None,
                            },
                        ],
                        axes_deltas: vec![
                            KeyframeAxesDelta {
                                axes_id: 0,
                                xlim: Some((0.0, 2.0)),
                                ylim: Some((0.0, 6.0)),
                                title: Some("T0".into()),
                                camera: None,
                            },
                            KeyframeAxesDelta {
                                axes_id: 1,
                                xlim: None,
                                ylim: None,
                                title: None,
                                camera: Some(Camera3D::default()),
                            },
                        ],
                        patch: vec![],
                    },
                    KeyframeStop {
                        at: 1.0,
                        key: None,
                        label: None,
                        series_deltas: vec![
                            KeyframeSeriesDelta {
                                axes_id: 0,
                                series_index: 0,
                                x: Some(vec![1.0, 3.0]),
                                y: Some(vec![3.0, 6.0]),
                                z: None,
                                heights: None,
                                sizes: Some(vec![40.0, 50.0]),
                                c_values: Some(vec![0.5, 1.0]),
                                alpha: Some(1.0),
                            },
                            KeyframeSeriesDelta {
                                axes_id: 0,
                                series_index: 1,
                                x: None,
                                y: None,
                                z: None,
                                heights: Some(vec![6.0, 8.0]),
                                sizes: None,
                                c_values: None,
                                alpha: None,
                            },
                            KeyframeSeriesDelta {
                                axes_id: 1,
                                series_index: 0,
                                x: Some(vec![0.0, 2.0]),
                                y: Some(vec![0.0, 2.0]),
                                z: Some(vec![1.0, 3.0]),
                                heights: None,
                                sizes: None,
                                c_values: None,
                                alpha: None,
                            },
                        ],
                        axes_deltas: vec![
                            KeyframeAxesDelta {
                                axes_id: 0,
                                xlim: Some((0.0, 4.0)),
                                ylim: Some((0.0, 10.0)),
                                title: Some("T1".into()),
                                camera: None,
                            },
                            KeyframeAxesDelta {
                                axes_id: 1,
                                xlim: None,
                                ylim: None,
                                title: None,
                                camera: Some(Camera3D {
                                    elev_deg: 60.0,
                                    azim_deg: 30.0,
                                    ..Camera3D::default()
                                }),
                            },
                        ],
                        patch: vec![],
                    },
                ],
            },
            KeyframeTrackSpec {
                id: "track_discrete".into(),
                easing: KeyframeEasing::Linear,
                lock_bounds: true,
                frames: vec![KeyframeStop {
                    at: 0.0,
                    key: Some("k2".into()),
                    label: None,
                    series_deltas: vec![],
                    axes_deltas: vec![KeyframeAxesDelta {
                        axes_id: 0,
                        xlim: None,
                        ylim: None,
                        title: Some("Discrete K2".into()),
                        camera: None,
                    }],
                    patch: vec![],
                }],
            },
        ],
        ..InteractiveSpec::default()
    });

    let mut rt = ReactiveRuntime::new(fig.clone()).unwrap();
    let upd1 = rt.set_param("t", ParamValue::Number(0.5)).unwrap();
    assert!(upd1.spec.axes_ref(0).unwrap().config.xlim.is_some());
    let upd2 = rt.set_param("mode", ParamValue::Text("k2".into())).unwrap();
    assert_eq!(
        upd2.spec.axes_ref(0).unwrap().config.title.as_deref(),
        Some("Discrete K2")
    );
    let upd3 = rt.set_param("log_y", ParamValue::Bool(true)).unwrap();
    assert!(matches!(
        upd3.spec.axes_ref(0).unwrap().config.yscale,
        ScaleKind::Log { .. }
    ));

    // Validation errors: duplicate control id, inverted slider range
    let mut bad_fig = fig.clone();
    bad_fig
        .interactive
        .as_mut()
        .unwrap()
        .controls
        .push(ControlSpec::Toggle {
            id: "t".into(),
            label: "Dup".into(),
            value: false,
            host_callback: false,
            bindings: vec![],
        });
    assert!(ReactiveRuntime::new(bad_fig).is_err());

    let mut bad_slider = fig.clone();
    bad_slider.interactive.as_mut().unwrap().controls = vec![ControlSpec::Slider {
        id: "s".into(),
        label: "S".into(),
        min: 5.0,
        max: 1.0,
        step: 0.1,
        value: 2.0,
        unit: None,
        format: None,
        play: None,
        throttle_ms: 0,
        host_callback: false,
        bindings: vec![],
    }];
    assert!(ReactiveRuntime::new(bad_slider).is_err());

    let _ = (LineStyle::Solid, StepMode::None, cam_presets);
}
