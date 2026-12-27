use std::collections::BTreeMap;

use serde_json::json;

use crate::CoreError;
use crate::camera::Camera3D;
use crate::reactive::{
    BindingEvaluator, ParamValue, ReactiveRuntime, UpdateTier, eval_easing, series_alpha,
};
use crate::scale::ScaleKind;
use crate::spec::{
    AxesProjection, AxisChannel, AxisLinkSpec, BrushMode, CameraLinkSpec, ControlBinding,
    ControlDock, ControlSpec, DropdownOption, FigureSpec, InteractiveLayoutSpec, InteractiveSpec,
    KeyframeAxesDelta, KeyframeEasing, KeyframeSeriesDelta, KeyframeStop, KeyframeTrackSpec,
    LoopMode, PatchTemplateOp, PatchTemplateValue, PlaybackSpec, SelectionBrushSpec, SeriesSpec,
    ShareMode,
};

fn sample_two_panel_spec() -> FigureSpec {
    let mut spec = FigureSpec::subplots(1, 2);
    spec.grid.share_x = ShareMode::None;
    spec.grid.share_y = ShareMode::None;
    let theme = spec.theme.clone();
    spec.axes[0].add_line(vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 3.0], Some("A"), &theme);
    spec.axes[0].add_scatter(vec![0.0, 1.0, 2.0], vec![0.5, 1.5, 2.5], Some("B"), &theme);
    spec.axes[1].add_line(vec![0.0, 1.0, 2.0], vec![3.0, 2.0, 1.0], Some("C"), &theme);
    spec
}

#[test]
fn figure_spec_without_interactive_omits_key_in_json() {
    let spec = sample_two_panel_spec();
    assert!(spec.interactive.is_none());
    let json_str = spec.to_json().expect("serialize");
    assert!(!json_str.contains("\"interactive\""));
    let roundtrip = FigureSpec::from_json(&json_str).expect("deserialize");
    assert_eq!(roundtrip, spec);
}

#[test]
fn interactive_spec_json_roundtrip_and_without_interactive() {
    let mut spec = sample_two_panel_spec();
    let inter = spec.interactive_mut();
    inter.layout = InteractiveLayoutSpec {
        dock: ControlDock::Bottom,
        show_toolbar: true,
        hover_inspector: true,
        link_shared_grid_axes: false,
    };
    inter.controls.push(ControlSpec::Slider {
        id: "t".to_string(),
        label: "Time".to_string(),
        min: 0.0,
        max: 10.0,
        step: 0.5,
        value: 2.0,
        unit: Some("s".to_string()),
        format: Some("{:.1}".to_string()),
        play: Some(PlaybackSpec {
            fps: 30.0,
            loop_mode: LoopMode::PingPong,
            autoplay: false,
        }),
        bindings: Vec::new(),
        throttle_ms: 16,
        host_callback: false,
    });
    inter.axis_links.push(AxisLinkSpec {
        id: "xy".to_string(),
        axes_ids: vec![0, 1],
        link_x: true,
        link_y: false,
    });
    inter.brushes.push(SelectionBrushSpec {
        id: "main".to_string(),
        axes_ids: vec![0, 1],
        modes: vec![BrushMode::Box, BrushMode::Lasso],
        default_mode: BrushMode::Lasso,
        linked: true,
        unselected_alpha: 0.25,
        highlight_color: None,
        host_callback: false,
    });

    spec.validate().expect("valid interactive spec");
    let json_str = spec.to_json().expect("serialize");
    assert!(json_str.contains("\"interactive\""));
    let roundtrip = FigureSpec::from_json(&json_str).expect("deserialize");
    assert_eq!(roundtrip, spec);

    let stripped = spec.without_interactive();
    assert!(stripped.interactive.is_none());
    let stripped_json = stripped.to_json().expect("serialize stripped");
    assert!(!stripped_json.contains("\"interactive\""));
}

#[test]
fn validation_rejects_invalid_controls_links_and_forbidden_patches() {
    // 1. Invalid slider range
    let mut spec = sample_two_panel_spec();
    spec.interactive_mut().controls.push(ControlSpec::Slider {
        id: "bad".to_string(),
        label: "Bad".to_string(),
        min: 5.0,
        max: 1.0,
        step: 0.1,
        value: 2.0,
        unit: None,
        format: None,
        play: None,
        bindings: Vec::new(),
        throttle_ms: 33,
        host_callback: false,
    });
    assert!(spec.validate().is_err());

    // 2. Duplicate control IDs
    let mut spec = sample_two_panel_spec();
    for _ in 0..2 {
        spec.interactive_mut().controls.push(ControlSpec::Toggle {
            id: "dup".to_string(),
            label: "Dup".to_string(),
            value: true,
            bindings: Vec::new(),
            host_callback: false,
        });
    }
    assert!(spec.validate().is_err());

    // 3. Invalid dropdown selected option
    let mut spec = sample_two_panel_spec();
    spec.interactive_mut().controls.push(ControlSpec::Dropdown {
        id: "dd".to_string(),
        label: "Mode".to_string(),
        options: vec![DropdownOption {
            value: "a".to_string(),
            label: "A".to_string(),
        }],
        selected: "missing".to_string(),
        bindings: Vec::new(),
        host_callback: false,
    });
    assert!(spec.validate().is_err());

    // 4. CameraLink on 2D axes rejected
    let mut spec = sample_two_panel_spec();
    spec.interactive_mut().camera_links.push(CameraLinkSpec {
        id: "cam".to_string(),
        axes_ids: vec![0, 1],
        sync_distance: true,
        sync_fov: false,
    });
    assert!(spec.validate().is_err());

    // 5. Forbidden self-referential /interactive or /spec_version patch rejected
    for forbidden in [
        "/interactive/controls/0/value",
        "/spec_version",
        "/schema_version",
    ] {
        let mut spec = sample_two_panel_spec();
        spec.interactive_mut().controls.push(ControlSpec::Toggle {
            id: "guard".to_string(),
            label: "Guard".to_string(),
            value: false,
            bindings: vec![ControlBinding::JsonPatchTemplate {
                ops: vec![PatchTemplateOp {
                    op: "replace".to_string(),
                    path: forbidden.to_string(),
                    value: Some(PatchTemplateValue::ControlValue),
                }],
                layout_invariant: false,
            }],
            host_callback: false,
        });
        assert!(
            spec.validate().is_err(),
            "expected {forbidden} to be rejected"
        );
    }

    // 6. Non-monotonic keyframe track rejected
    let mut spec = sample_two_panel_spec();
    spec.interactive_mut().keyframes.push(KeyframeTrackSpec {
        id: "bad_kf".to_string(),
        frames: vec![
            KeyframeStop {
                at: 2.0,
                key: None,
                label: None,
                series_deltas: Vec::new(),
                axes_deltas: Vec::new(),
                patch: Vec::new(),
            },
            KeyframeStop {
                at: 1.0,
                key: None,
                label: None,
                series_deltas: Vec::new(),
                axes_deltas: Vec::new(),
                patch: Vec::new(),
            },
        ],
        easing: KeyframeEasing::Linear,
        lock_bounds: false,
    });
    assert!(spec.validate().is_err());
}

#[test]
fn runtime_evaluates_visibility_scale_grid_and_patch_bindings() {
    let mut spec = sample_two_panel_spec();
    // Set custom original alpha on series 0 to verify exact restoration.
    if let SeriesSpec::Line { alpha, .. } = &mut spec.axes[0].series[0] {
        *alpha = 0.72;
    }

    let inter = spec.interactive_mut();
    inter.controls.push(ControlSpec::Toggle {
        id: "show_a".to_string(),
        label: "Show A".to_string(),
        value: true,
        bindings: vec![ControlBinding::SeriesVisibility {
            axes_id: 0,
            series_indices: vec![0],
            invert: false,
        }],
        host_callback: false,
    });
    inter.controls.push(ControlSpec::Toggle {
        id: "log_y".to_string(),
        label: "Log Y".to_string(),
        value: false,
        bindings: vec![ControlBinding::AxisScale {
            axes_id: 0,
            axis: AxisChannel::Y,
            when_true: ScaleKind::Log { base: 10.0 },
            when_false: ScaleKind::Linear,
        }],
        host_callback: false,
    });
    inter.controls.push(ControlSpec::Toggle {
        id: "grid".to_string(),
        label: "Grid".to_string(),
        value: false,
        bindings: vec![ControlBinding::GridVisibility {
            axes_ids: vec![0, 1],
        }],
        host_callback: false,
    });
    inter.controls.push(ControlSpec::Slider {
        id: "gain".to_string(),
        label: "Gain".to_string(),
        min: 0.0,
        max: 10.0,
        step: 0.5,
        value: 1.0,
        unit: None,
        format: None,
        play: None,
        bindings: vec![ControlBinding::JsonPatchTemplate {
            ops: vec![
                PatchTemplateOp {
                    op: "replace".to_string(),
                    path: "/axes/0/config/title".to_string(),
                    value: Some(PatchTemplateValue::FormatString {
                        template: "Gain = {value}".to_string(),
                        precision: Some(1),
                    }),
                },
                PatchTemplateOp {
                    op: "replace".to_string(),
                    path: "/axes/0/series/0/Line/linewidth".to_string(),
                    value: Some(PatchTemplateValue::Affine {
                        scale: 0.5,
                        offset: 1.0,
                        clamp_min: Some(1.0),
                        clamp_max: Some(4.0),
                    }),
                },
            ],
            layout_invariant: true,
        }],
        throttle_ms: 33,
        host_callback: false,
    });

    let mut rt = ReactiveRuntime::new(spec).expect("runtime");

    // Hide series 0 -> VisibilityOnly, alpha becomes 0.0
    let eff = rt
        .set_param("show_a", ParamValue::Bool(false))
        .expect("hide");
    assert_eq!(eff.tier, UpdateTier::VisibilityOnly);
    assert_eq!(series_alpha(&eff.spec.axes[0].series[0]), 0.0);

    // Show series 0 -> restores exact original 0.72 alpha
    let eff = rt
        .set_param("show_a", ParamValue::Bool(true))
        .expect("show");
    assert_eq!(eff.tier, UpdateTier::VisibilityOnly);
    assert!((series_alpha(&eff.spec.axes[0].series[0]) - 0.72).abs() < 1e-6);

    // Switch axis scale -> FullLayoutAndRebuild
    let eff = rt
        .set_param("log_y", ParamValue::Bool(true))
        .expect("log y");
    assert_eq!(eff.tier, UpdateTier::FullLayoutAndRebuild);
    assert_eq!(
        eff.spec.axes[0].config.yscale,
        ScaleKind::Log { base: 10.0 }
    );

    // Toggle grid -> FullLayoutAndRebuild
    let eff = rt.set_param("grid", ParamValue::Bool(true)).expect("grid");
    assert_eq!(eff.tier, UpdateTier::FullLayoutAndRebuild);
    assert_eq!(eff.spec.axes[0].config.grid_x, Some(true));
    assert_eq!(eff.spec.axes[1].config.grid_y, Some(true));

    // Patch template -> DataOnlyLayoutInvariant
    let eff = rt.set_param("gain", ParamValue::Number(4.0)).expect("gain");
    assert_eq!(eff.tier, UpdateTier::DataOnlyLayoutInvariant);
    assert_eq!(eff.spec.axes[0].config.title.as_deref(), Some("Gain = 4.0"));
    if let SeriesSpec::Line { linewidth, .. } = &eff.spec.axes[0].series[0] {
        assert!((*linewidth - 3.0).abs() < 1e-9);
    } else {
        panic!("expected line series");
    }
}

#[test]
fn runtime_evaluates_keyframe_interpolation_camera_preset_and_slice_index() {
    let mut spec = FigureSpec::subplots(1, 2);
    let theme = spec.theme.clone();
    spec.axes[0].add_line(vec![0.0, 1.0], vec![0.0, 1.0], None, &theme);
    spec.axes[1].projection = AxesProjection::ThreeD(Camera3D::default());
    spec.axes[1].add_line(vec![0.0, 1.0], vec![0.0, 1.0], None, &theme);

    let mut presets = BTreeMap::new();
    presets.insert(
        "iso".to_string(),
        Camera3D {
            elev_deg: 30.0,
            azim_deg: -45.0,
            distance: 2.5,
            fov_deg: 38.0,
            orthographic: false,
        },
    );
    presets.insert(
        "top".to_string(),
        Camera3D {
            elev_deg: 89.0,
            azim_deg: 0.0,
            distance: 3.0,
            fov_deg: 35.0,
            orthographic: true,
        },
    );

    let inter = spec.interactive_mut();
    inter.keyframes.push(KeyframeTrackSpec {
        id: "wave".to_string(),
        easing: KeyframeEasing::Linear,
        lock_bounds: true,
        frames: vec![
            KeyframeStop {
                at: 0.0,
                key: Some("start".to_string()),
                label: None,
                series_deltas: vec![KeyframeSeriesDelta {
                    axes_id: 0,
                    series_index: 0,
                    x: None,
                    y: Some(vec![0.0, 2.0]),
                    z: None,
                    sizes: None,
                    c_values: None,
                    heights: None,
                    alpha: Some(0.2),
                }],
                axes_deltas: vec![KeyframeAxesDelta {
                    axes_id: 0,
                    xlim: Some((0.0, 1.0)),
                    ylim: Some((0.0, 4.0)),
                    title: Some("t=0".to_string()),
                    camera: None,
                }],
                patch: Vec::new(),
            },
            KeyframeStop {
                at: 10.0,
                key: Some("end".to_string()),
                label: None,
                series_deltas: vec![KeyframeSeriesDelta {
                    axes_id: 0,
                    series_index: 0,
                    x: None,
                    y: Some(vec![2.0, 6.0]),
                    z: None,
                    sizes: None,
                    c_values: None,
                    heights: None,
                    alpha: Some(1.0),
                }],
                axes_deltas: vec![KeyframeAxesDelta {
                    axes_id: 0,
                    xlim: Some((0.0, 1.0)),
                    ylim: Some((0.0, 8.0)),
                    title: Some("t=10".to_string()),
                    camera: None,
                }],
                patch: Vec::new(),
            },
        ],
    });
    inter.controls.push(ControlSpec::Slider {
        id: "t".to_string(),
        label: "Time".to_string(),
        min: 0.0,
        max: 10.0,
        step: 0.5,
        value: 0.0,
        unit: None,
        format: None,
        play: None,
        bindings: vec![ControlBinding::KeyframeTrack {
            track_id: "wave".to_string(),
            interpolate: true,
        }],
        throttle_ms: 33,
        host_callback: false,
    });
    inter.controls.push(ControlSpec::Dropdown {
        id: "cam".to_string(),
        label: "Camera".to_string(),
        options: vec![
            DropdownOption {
                value: "iso".to_string(),
                label: "Isometric".to_string(),
            },
            DropdownOption {
                value: "top".to_string(),
                label: "Top".to_string(),
            },
        ],
        selected: "iso".to_string(),
        bindings: vec![ControlBinding::CameraPreset {
            axes_id: 1,
            presets,
        }],
        host_callback: false,
    });
    inter.controls.push(ControlSpec::Slider {
        id: "zorder_slice".to_string(),
        label: "Layer".to_string(),
        min: 0.0,
        max: 10.0,
        step: 1.0,
        value: 0.0,
        unit: None,
        format: None,
        play: None,
        bindings: vec![ControlBinding::SliceIndex {
            axes_id: 0,
            series_index: 0,
            pointer: "/Line/zorder".to_string(),
        }],
        throttle_ms: 33,
        host_callback: false,
    });

    let mut rt = ReactiveRuntime::new(spec).expect("runtime");

    // Midpoint interpolation t = 5.0 -> y = [1.0, 4.0], alpha = 0.6, ylim = (0.0, 6.0)
    let eff = rt.set_param("t", ParamValue::Number(5.0)).expect("scrub");
    assert_eq!(eff.tier, UpdateTier::DataOnlyLayoutInvariant);
    if let SeriesSpec::Line { y, alpha, .. } = &eff.spec.axes[0].series[0] {
        assert!((y[0] - 1.0).abs() < 1e-9);
        assert!((y[1] - 4.0).abs() < 1e-9);
        assert!((*alpha - 0.6).abs() < 1e-5);
    } else {
        panic!("expected line series");
    }
    assert_eq!(eff.spec.axes[0].config.ylim, Some((0.0, 6.0)));

    // Camera preset switch -> UniformViewOnly
    let eff = rt
        .set_param("cam", ParamValue::Text("top".to_string()))
        .expect("cam");
    assert_eq!(eff.tier, UpdateTier::UniformViewOnly);
    match &eff.spec.axes[1].projection {
        AxesProjection::ThreeD(cam) => {
            assert!((cam.elev_deg - 89.0).abs() < 1e-9);
            assert!(cam.orthographic);
        }
        _ => panic!("expected 3D axes"),
    }

    // SliceIndex binding -> DataOnlyLayoutInvariant
    let eff = rt
        .set_param("zorder_slice", ParamValue::Number(7.0))
        .expect("slice");
    assert_eq!(eff.tier, UpdateTier::DataOnlyLayoutInvariant);
    if let SeriesSpec::Line { zorder, .. } = &eff.spec.axes[0].series[0] {
        assert_eq!(*zorder, 7);
    }
}

#[test]
fn plugin_evaluator_and_link_peers_work() {
    struct CustomTitlePlugin;
    impl BindingEvaluator for CustomTitlePlugin {
        fn evaluate(
            &self,
            plugin_kind: &str,
            value: &ParamValue,
            spec: &mut FigureSpec,
        ) -> Result<Option<UpdateTier>, CoreError> {
            if plugin_kind == "range_slider" {
                spec.suptitle = Some(format!("Range: {}", value.to_key_string()));
                return Ok(Some(UpdateTier::DataOnlyLayoutInvariant));
            }
            Ok(None)
        }
    }

    let mut spec = FigureSpec::subplots(2, 2);
    spec.grid.share_x = ShareMode::Col;
    spec.grid.share_y = ShareMode::None;
    spec.axes[2].projection = AxesProjection::ThreeD(Camera3D::default());
    spec.axes[3].projection = AxesProjection::ThreeD(Camera3D::default());

    let inter = spec.interactive_mut();
    inter.controls.push(ControlSpec::Custom {
        id: "rng".to_string(),
        label: "Range".to_string(),
        plugin_kind: "range_slider".to_string(),
        value: json!([1, 5]),
        config: json!({"min": 0, "max": 10}),
        bindings: Vec::new(),
        host_callback: false,
    });
    inter.axis_links.push(AxisLinkSpec {
        id: "top_row".to_string(),
        axes_ids: vec![0, 1],
        link_x: false,
        link_y: true,
    });
    inter.camera_links.push(CameraLinkSpec {
        id: "cams".to_string(),
        axes_ids: vec![2, 3],
        sync_distance: true,
        sync_fov: true,
    });

    let mut rt = ReactiveRuntime::new(spec).expect("runtime");
    let plugin = CustomTitlePlugin;
    let eff = rt
        .set_param_with_plugins("rng", ParamValue::Custom(json!([2, 8])), &[&plugin])
        .expect("plugin eval");
    assert_eq!(eff.tier, UpdateTier::DataOnlyLayoutInvariant);
    assert_eq!(eff.spec.suptitle.as_deref(), Some("Range: [2,8]"));

    // Axes 0 shares y explicitly with axes 1 (axes 2 is 3D so excluded from 2D grid sharing).
    assert_eq!(rt.resolve_axis_link_peers(0), vec![(1, false, true)]);
    assert_eq!(rt.resolve_camera_link_peers(2), vec![(3, true, true)]);
    assert_eq!(rt.resolve_camera_link_peers(3), vec![(2, true, true)]);
}

#[test]
fn easing_curves_hit_endpoints_and_monotonic_bounds() {
    for easing in [
        KeyframeEasing::Linear,
        KeyframeEasing::QuadOut,
        KeyframeEasing::CubicInOut,
        KeyframeEasing::ExpOut,
        KeyframeEasing::Spring,
    ] {
        assert!((eval_easing(0.0, easing) - 0.0).abs() < 1e-9);
        assert!((eval_easing(1.0, easing) - 1.0).abs() < 1e-9);
        assert!(eval_easing(0.5, easing).is_finite());
    }
    assert!(eval_easing(0.5, KeyframeEasing::QuadOut) > 0.5);
    assert!((eval_easing(0.5, KeyframeEasing::CubicInOut) - 0.5).abs() < 1e-9);
}

#[test]
fn interactive_spec_default_is_empty() {
    let inter = InteractiveSpec::default();
    assert!(inter.is_empty());
    assert!(inter.layout.show_toolbar);
    assert!(inter.layout.hover_inspector);
    assert!(inter.layout.link_shared_grid_axes);
    assert_eq!(inter.layout.dock, ControlDock::Auto);
}
