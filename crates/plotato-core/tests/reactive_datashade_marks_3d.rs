use std::collections::BTreeMap;

use plotato_core::datashade::{
    DatashadeAgg, DatashadeConfig, DatashadeHow, apply_datashade_categorical,
    apply_datashade_lines, apply_datashade_points,
};
use plotato_core::reactive::{ParamValue, ReactiveRuntime, UpdateTier};
use plotato_core::scene3d::{
    Frame3D, SceneContent, TransferTable, eval_opacity_curve, flatten, oct_decode_snorm16,
    oct_encode_snorm16, shade_studio,
};
use plotato_core::{
    AxesProjection, AxisChannel, AxisLinkSpec, BrushMode, Camera3D, CameraLinkSpec, ColorNorm,
    ControlBinding, ControlSpec, DisplayRect, DropdownOption, FigureSpec, InteractiveSpec,
    KeyframeEasing, KeyframeSeriesDelta, KeyframeStop, KeyframeTrackSpec, LoopMode,
    PatchTemplateOp, PatchTemplateValue, PlaybackSpec, ScaleKind, SelectionBrushSpec, SeriesSpec,
};
use plotato_style::Color;
use serde_json::json;

#[test]
fn reactive_runtime_evaluates_all_control_specs_bindings_keyframes_and_validations() {
    let mut fig = FigureSpec::subplots(1, 3);
    fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 3.0], Some("L0"))
        .unwrap();
    fig.add_scatter(0, vec![0.5, 1.5], vec![1.5, 2.5], Some("S0"))
        .unwrap();
    fig.add_line(1, vec![0.0, 1.0, 2.0], vec![2.0, 1.0, 3.0], Some("L1"))
        .unwrap();
    fig.axes_mut(2).unwrap().projection = AxesProjection::ThreeD(Camera3D::default());

    let mut cam_presets = BTreeMap::new();
    cam_presets.insert("front".to_string(), Camera3D::default());
    let top_cam = Camera3D {
        elev_deg: 85.0,
        azim_deg: 0.0,
        ..Camera3D::default()
    };
    cam_presets.insert("top".to_string(), top_cam);

    let mut map_cases = BTreeMap::new();
    map_cases.insert("front".to_string(), json!("Front View"));
    map_cases.insert("top".to_string(), json!("Top View"));

    let inter = InteractiveSpec {
        controls: vec![
            ControlSpec::Slider {
                id: "phase".to_string(),
                label: "Phase".to_string(),
                min: 0.0,
                max: 1.0,
                step: 0.1,
                value: 0.0,
                unit: Some("rad".to_string()),
                format: Some("{:.2}".to_string()),
                play: Some(PlaybackSpec {
                    fps: 24.0,
                    loop_mode: LoopMode::PingPong,
                    autoplay: false,
                }),
                bindings: vec![
                    ControlBinding::KeyframeTrack {
                        track_id: "track0".to_string(),
                        interpolate: true,
                    },
                    ControlBinding::JsonPatchTemplate {
                        ops: vec![
                            PatchTemplateOp {
                                op: "replace".to_string(),
                                path: "/suptitle".to_string(),
                                value: Some(PatchTemplateValue::FormatString {
                                    template: "Phase = {value}".to_string(),
                                    precision: Some(2),
                                }),
                            },
                            PatchTemplateOp {
                                op: "replace".to_string(),
                                path: "/axes/0/config/xlim".to_string(),
                                value: Some(PatchTemplateValue::Literal {
                                    value: json!([0.0, 3.0]),
                                }),
                            },
                        ],
                        layout_invariant: true,
                    },
                ],
                throttle_ms: 16,
                host_callback: true,
            },
            ControlSpec::Toggle {
                id: "vis_and_log".to_string(),
                label: "Log & Vis".to_string(),
                value: true,
                bindings: vec![
                    ControlBinding::SeriesVisibility {
                        axes_id: 0,
                        series_indices: vec![1],
                        invert: false,
                    },
                    ControlBinding::GridVisibility {
                        axes_ids: vec![0, 1],
                    },
                    ControlBinding::AxisScale {
                        axes_id: 1,
                        axis: AxisChannel::Y,
                        when_true: ScaleKind::Log { base: 10.0 },
                        when_false: ScaleKind::Linear,
                    },
                ],
                host_callback: false,
            },
            ControlSpec::Dropdown {
                id: "view".to_string(),
                label: "View".to_string(),
                options: vec![
                    DropdownOption {
                        value: "front".to_string(),
                        label: "Front".to_string(),
                    },
                    DropdownOption {
                        value: "top".to_string(),
                        label: "Top".to_string(),
                    },
                ],
                selected: "front".to_string(),
                bindings: vec![
                    ControlBinding::CameraPreset {
                        axes_id: 2,
                        presets: cam_presets,
                    },
                    ControlBinding::JsonPatchTemplate {
                        ops: vec![PatchTemplateOp {
                            op: "replace".to_string(),
                            path: "/axes/2/config/title".to_string(),
                            value: Some(PatchTemplateValue::Map {
                                cases: map_cases,
                                default: Some(json!("Default View")),
                            }),
                        }],
                        layout_invariant: true,
                    },
                ],
                host_callback: false,
            },
            ControlSpec::Slider {
                id: "affine_ctrl".to_string(),
                label: "Affine".to_string(),
                min: 0.0,
                max: 10.0,
                step: 1.0,
                value: 2.0,
                unit: None,
                format: None,
                play: None,
                bindings: vec![ControlBinding::JsonPatchTemplate {
                    ops: vec![PatchTemplateOp {
                        op: "replace".to_string(),
                        path: "/axes/0/series/0/Line/linewidth".to_string(),
                        value: Some(PatchTemplateValue::Affine {
                            scale: 0.5,
                            offset: 0.5,
                            clamp_min: Some(0.5),
                            clamp_max: Some(4.0),
                        }),
                    }],
                    layout_invariant: true,
                }],
                throttle_ms: 0,
                host_callback: false,
            },
        ],
        axis_links: vec![AxisLinkSpec {
            id: "link_xy".to_string(),
            axes_ids: vec![0, 1],
            link_x: true,
            link_y: false,
        }],
        camera_links: vec![],
        brushes: vec![SelectionBrushSpec {
            id: "b0".to_string(),
            axes_ids: vec![0, 1],
            modes: vec![BrushMode::Box, BrushMode::Lasso],
            default_mode: BrushMode::Box,
            linked: true,
            unselected_alpha: 0.2,
            highlight_color: Some(Color::from_hex("#f59e0b").unwrap()),
            host_callback: false,
        }],
        keyframes: vec![KeyframeTrackSpec {
            id: "track0".to_string(),
            frames: vec![
                KeyframeStop {
                    at: 0.0,
                    key: Some("k0".to_string()),
                    label: Some("Start".to_string()),
                    series_deltas: vec![KeyframeSeriesDelta {
                        axes_id: 0,
                        series_index: 0,
                        x: None,
                        y: Some(vec![1.0, 2.0, 3.0]),
                        z: None,
                        sizes: None,
                        c_values: None,
                        heights: None,
                        alpha: Some(1.0),
                    }],
                    axes_deltas: vec![],
                    patch: vec![],
                },
                KeyframeStop {
                    at: 1.0,
                    key: Some("k1".to_string()),
                    label: Some("End".to_string()),
                    series_deltas: vec![KeyframeSeriesDelta {
                        axes_id: 0,
                        series_index: 0,
                        x: None,
                        y: Some(vec![3.0, 4.0, 5.0]),
                        z: None,
                        sizes: None,
                        c_values: None,
                        heights: None,
                        alpha: Some(0.5),
                    }],
                    axes_deltas: vec![],
                    patch: vec![],
                },
            ],
            easing: KeyframeEasing::CubicInOut,
            lock_bounds: true,
        }],
        layout: Default::default(),
    };

    fig.interactive = Some(inter);
    fig.validate().expect("rich interactive spec must validate");

    let mut rt = ReactiveRuntime::new(fig.clone()).expect("ReactiveRuntime::new should succeed");
    let e_phase = rt.set_param("phase", ParamValue::Number(0.5)).unwrap();
    assert_eq!(e_phase.spec.suptitle.as_deref(), Some("Phase = 0.50"));
    if let SeriesSpec::Line { y, .. } = &e_phase.spec.axes[0].series[0] {
        assert!((y[0] - 2.0).abs() < 1e-6);
    }

    let e_toggle = rt
        .set_param("vis_and_log", ParamValue::Bool(false))
        .unwrap();
    assert_eq!(e_toggle.tier, UpdateTier::FullLayoutAndRebuild);
    assert_eq!(e_toggle.spec.axes[1].config.yscale, ScaleKind::Linear);

    let e_view = rt
        .set_param("view", ParamValue::Text("top".to_string()))
        .unwrap();
    assert_eq!(
        e_view.spec.axes[2].config.title.as_deref(),
        Some("Top View")
    );

    let e_aff = rt
        .set_param("affine_ctrl", ParamValue::Number(4.0))
        .unwrap();
    if let SeriesSpec::Line { linewidth, .. } = &e_aff.spec.axes[0].series[0] {
        assert!((*linewidth - 2.5).abs() < 1e-6);
    }

    assert!(
        rt.set_param("missing_ctrl", ParamValue::Number(1.0))
            .is_err()
    );

    // Validation error branches in reactive/validate.rs.
    let mut bad = FigureSpec::subplots(1, 2);
    bad.interactive = Some(InteractiveSpec {
        controls: vec![ControlSpec::Slider {
            id: "s1".to_string(),
            label: "S".to_string(),
            min: 5.0,
            max: 2.0,
            step: 1.0,
            value: 3.0,
            unit: None,
            format: None,
            play: None,
            bindings: vec![],
            throttle_ms: 33,
            host_callback: false,
        }],
        ..InteractiveSpec::default()
    });
    assert!(bad.validate().is_err());

    bad.interactive = Some(InteractiveSpec {
        controls: vec![ControlSpec::Slider {
            id: "s1".to_string(),
            label: "S".to_string(),
            min: 0.0,
            max: 1.0,
            step: 0.0,
            value: 0.5,
            unit: None,
            format: None,
            play: None,
            bindings: vec![],
            throttle_ms: 33,
            host_callback: false,
        }],
        ..InteractiveSpec::default()
    });
    assert!(bad.validate().is_err());

    bad.interactive = Some(InteractiveSpec {
        controls: vec![ControlSpec::Dropdown {
            id: "d1".to_string(),
            label: "D".to_string(),
            options: vec![DropdownOption {
                value: "a".to_string(),
                label: "A".to_string(),
            }],
            selected: "z".to_string(),
            bindings: vec![],
            host_callback: false,
        }],
        ..InteractiveSpec::default()
    });
    assert!(bad.validate().is_err());

    bad.interactive = Some(InteractiveSpec {
        camera_links: vec![CameraLinkSpec {
            id: "cl".to_string(),
            axes_ids: vec![0, 0],
            sync_distance: true,
            sync_fov: false,
        }],
        ..InteractiveSpec::default()
    });
    assert!(bad.validate().is_err());
}

#[test]
fn datashade_covers_all_transfer_functions_reductions_lines_and_categorical() {
    let n = 400usize;
    let xs: Vec<f64> = (0..n).map(|i| (i % 40) as f64 * 0.25).collect();
    let ys: Vec<f64> = (0..n)
        .map(|i| ((i as f64) * 0.17).sin() * 5.0 + (i / 40) as f64 * 0.3)
        .collect();
    let pos_vals: Vec<f64> = (0..n).map(|i| 1.0 + (i % 15) as f64).collect();
    let signed_vals: Vec<f64> = (0..n).map(|i| (i % 20) as f64 - 10.0).collect();

    // Test EVERY DatashadeHow transfer function (including Log with vmin > 0, vmin == 0, vmin < 0).
    for (how, vals) in [
        (DatashadeHow::EqHist, None),
        (DatashadeHow::Linear, Some(pos_vals.as_slice())),
        (DatashadeHow::Log, Some(pos_vals.as_slice())),
        (DatashadeHow::Log, Some(signed_vals.as_slice())),
        (DatashadeHow::Log, None),
        (DatashadeHow::Cbrt, Some(signed_vals.as_slice())),
        (DatashadeHow::Power(0.6), Some(pos_vals.as_slice())),
    ] {
        let mut fig = FigureSpec::subplots(1, 1);
        let cfg = DatashadeConfig {
            nx: 48,
            ny: 36,
            how,
            agg: if vals.is_some() {
                DatashadeAgg::Mean
            } else {
                DatashadeAgg::Count
            },
            spread_px: 1,
            cmap: "Viridis".to_string(),
            ..DatashadeConfig::default()
        };
        let res = apply_datashade_points(&mut fig, 0, &xs, &ys, vals, &cfg).unwrap();
        assert_eq!((res.nx, res.ny), (48, 36));
        assert!(!fig.axes[0].series.is_empty());
    }

    // Test ALL reductions: Sum, Min, Max, Std, Any.
    for agg in [
        DatashadeAgg::Sum,
        DatashadeAgg::Min,
        DatashadeAgg::Max,
        DatashadeAgg::Std,
        DatashadeAgg::Any,
    ] {
        let mut fig = FigureSpec::subplots(1, 1);
        let cfg = DatashadeConfig {
            nx: 32,
            ny: 24,
            agg,
            how: DatashadeHow::Linear,
            ..DatashadeConfig::default()
        };
        let res = apply_datashade_points(&mut fig, 0, &xs, &ys, Some(&pos_vals), &cfg).unwrap();
        assert_eq!((res.nx, res.ny), (32, 24));
    }

    // Line datashade + categorical datashade.
    let mut lfig = FigureSpec::subplots(1, 1);
    let lcfg = DatashadeConfig {
        nx: 40,
        ny: 30,
        how: DatashadeHow::EqHist,
        ..DatashadeConfig::default()
    };
    let lres = apply_datashade_lines(&mut lfig, 0, &xs, &ys, None, &lcfg).unwrap();
    assert_eq!((lres.nx, lres.ny), (40, 30));

    let mut cfig = FigureSpec::subplots(1, 1);
    let cats: Vec<u32> = (0..n).map(|i| (i % 3) as u32).collect();
    let palette: [[u8; 4]; 3] = [[239, 68, 68, 255], [34, 197, 94, 255], [59, 130, 246, 255]];
    let cres = apply_datashade_categorical(&mut cfig, 0, &xs, &ys, &cats, &palette, &lcfg).unwrap();
    assert_eq!((cres.nx, cres.ny), (40, 30));
}

#[test]
fn scene3d_material_transfer_frame_and_flatten_invariants() {
    for n in [
        [0.0_f32, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
        [-0.577_35, 0.577_35, -0.577_35],
    ] {
        let enc = oct_encode_snorm16(n.into());
        let dec = oct_decode_snorm16(enc);
        let dot = n[0] * dec.x + n[1] * dec.y + n[2] * dec.z;
        assert!(dot > 0.99, "oct roundtrip error for {n:?} -> {dec:?}");
    }

    let shaded = shade_studio(
        [0.2, 0.5, 0.8].into(),
        [0.0, 0.0, 1.0].into(),
        [0.0, 0.0, 0.0].into(),
        [0.0, 0.0, 3.0, 1.0].into(),
        &Default::default(),
    );
    assert!(shaded.x.is_finite() && shaded.y.is_finite() && shaded.z.is_finite());

    let knots = [[0.0, 0.0], [0.5, 0.4], [1.0, 1.0]];
    assert!((eval_opacity_curve(&knots, 0.25) - 0.2).abs() < 1e-6);
    assert!((eval_opacity_curve(&knots, 1.5) - 1.0).abs() < 1e-6);
    let cmap = plotato_style::Colormap::by_name("Viridis").unwrap();
    let table = TransferTable::build(&cmap, &ColorNorm::Linear, 0.0, 1.0, &knots, 1.0, 1.0);
    assert_eq!(
        table.to_rgba8_bytes().len(),
        plotato_core::scene3d::TRANSFER_TABLE_LEN * 4
    );
    assert!(table.sample(0.5)[3] > 0.0);
    assert_eq!(table.sample(f32::NAN)[3], 0.0);

    let cam = Camera3D::default();
    let frame = Frame3D::from_axes_bounds(
        cam,
        DisplayRect {
            x: 0.0,
            y: 0.0,
            width: 200.0,
            height: 150.0,
        },
        (0.0, 1.0),
        (0.0, 1.0),
        (0.0, 1.0),
        [ScaleKind::Linear, ScaleKind::Linear, ScaleKind::Linear],
        false,
        false,
    );
    let content = SceneContent::default();
    let flat = flatten(&content, &frame, &Default::default(), "svg").unwrap();
    assert!(flat.commands.is_empty());
}
