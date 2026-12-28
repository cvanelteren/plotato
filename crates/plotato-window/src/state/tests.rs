use super::*;
use plotato_core::{
    AxisChannel, AxisLinkSpec, ControlBinding, ControlSpec, DropdownOption, KeyframeEasing,
    KeyframeSeriesDelta, KeyframeStop, KeyframeTrackSpec, ScaleKind, SeriesSpec,
};
use plotato_style::{Color, MarkerShape};
use std::collections::BTreeMap;

fn make_2d_state() -> ViewerState {
    let mut fig = FigureSpec::subplots(1, 1).with_suptitle("History & Hover Test");
    fig.add_line(
        0,
        vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
        vec![1.0, 3.0, 2.0, 5.0, 4.0, 7.0],
        Some("Signal"),
    )
    .unwrap();
    let ax = fig.axes_mut(0).unwrap();
    ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
    ViewerState::new(fig).unwrap()
}

#[test]
fn view_history_2d_undo_redo_and_branch_clear() {
    let mut state = make_2d_state();
    assert!(!state.can_undo());
    assert!(!state.can_redo());
    assert!(!state.undo_view());
    assert!(!state.redo_view());
    assert_eq!(state.history_cap(), DEFAULT_VIEW_HISTORY_CAP);

    let pb = state.layout.axes[0].plot_box;
    let cx = pb.center_x();
    let cy = pb.center_y();

    assert!(state.zoom_at(cx, cy, 0.5));
    assert_eq!(state.undo_len(), 1);
    let z1_xlim = state.current_spec.axes[0].config.xlim.unwrap();

    assert!(state.drag(cx, cy, pb.width * 0.2, 0.0));
    assert_eq!(state.undo_len(), 2);
    let p1_xlim = state.current_spec.axes[0].config.xlim.unwrap();
    assert!((p1_xlim.0 - 1.5).abs() < 1e-6 && (p1_xlim.1 - 6.5).abs() < 1e-6);

    assert!(state.undo_view());
    assert_eq!(state.current_spec.axes[0].config.xlim, Some(z1_xlim));
    assert!(state.undo_view());
    assert_eq!(state.current_spec.axes[0].config.xlim, Some((0.0, 10.0)));
    assert!(state.redo_view());
    assert_eq!(state.current_spec.axes[0].config.xlim, Some(z1_xlim));
    assert!(state.zoom_at(cx, cy, 0.5));
    assert!(!state.can_redo());
}

#[test]
fn view_history_3d_and_globe_camera_undo_redo() {
    let mut fig = FigureSpec::subplots(1, 2);
    fig.axes[0].projection = AxesProjection::ThreeD(Camera3D {
        elev_deg: 25.0,
        azim_deg: -45.0,
        distance: 2.5,
        ..Camera3D::default()
    });
    fig.axes[1].projection = AxesProjection::Globe3D {
        camera: Camera3D {
            elev_deg: 15.0,
            azim_deg: 10.0,
            distance: 3.0,
            ..Camera3D::default()
        },
        show_coastlines: true,
        show_graticules: true,
        ocean_color: Color::from_hex("#2b5b84").unwrap(),
        land_color: Color::from_hex("#7ea870").unwrap(),
        show_borders: false,
        show_rivers: false,
    };

    let mut state = ViewerState::new(fig).unwrap();
    let pb0 = state.layout.axes[0].plot_box;
    let pb1 = state.layout.axes[1].plot_box;

    assert!(state.drag(pb0.center_x(), pb0.center_y(), 20.0, 10.0));
    let orbited_cam = match &state.current_spec.axes[0].projection {
        AxesProjection::ThreeD(c) => c.clone(),
        _ => panic!("expected ThreeD"),
    };
    assert!(orbited_cam.azim_deg < -45.0 && orbited_cam.elev_deg > 25.0);

    assert!(state.zoom_at(pb0.center_x(), pb0.center_y(), 0.8));
    assert!(state.drag(pb1.center_x(), pb1.center_y(), -10.0, 5.0));
    assert_eq!(state.undo_len(), 3);

    assert!(state.undo_view());
    if let AxesProjection::Globe3D { camera, .. } = &state.current_spec.axes[1].projection {
        assert!((camera.azim_deg - 10.0).abs() < 1e-6);
        assert!((camera.elev_deg - 15.0).abs() < 1e-6);
    } else {
        panic!("expected Globe3D");
    }

    assert!(state.undo_view());
    if let AxesProjection::ThreeD(cam) = &state.current_spec.axes[0].projection {
        assert!((cam.distance - 2.5).abs() < 1e-6);
        assert!((cam.azim_deg - orbited_cam.azim_deg).abs() < 1e-6);
    } else {
        panic!("expected ThreeD");
    }

    assert!(state.undo_view());
    if let AxesProjection::ThreeD(cam) = &state.current_spec.axes[0].projection {
        assert!((cam.azim_deg - (-45.0)).abs() < 1e-6);
        assert!((cam.elev_deg - 25.0).abs() < 1e-6);
    } else {
        panic!("expected ThreeD");
    }

    assert!(state.redo_view());
    if let AxesProjection::ThreeD(cam) = &state.current_spec.axes[0].projection {
        assert!((cam.azim_deg - orbited_cam.azim_deg).abs() < 1e-6);
        assert!((cam.elev_deg - orbited_cam.elev_deg).abs() < 1e-6);
    } else {
        panic!("expected ThreeD");
    }
}

#[test]
fn axis_links_propagate_2d_pan_and_zoom_and_undo_atomically() {
    // 1. Explicit AxisLinkSpec (link_x=true, link_y=false) with grid auto-sharing disabled
    let mut fig = FigureSpec::subplots(1, 2);
    fig.add_line(0, vec![0.0, 10.0], vec![0.0, 10.0], None)
        .unwrap();
    fig.add_line(1, vec![0.0, 10.0], vec![0.0, 100.0], None)
        .unwrap();
    fig.axes[0].set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
    fig.axes[1].set_xlim(0.0, 10.0).set_ylim(0.0, 100.0);
    fig.interactive_mut().layout.link_shared_grid_axes = false;
    fig.interactive_mut().axis_links.push(AxisLinkSpec {
        id: "sync_x".to_string(),
        axes_ids: vec![0, 1],
        link_x: true,
        link_y: false,
    });

    let mut state = ViewerState::new(fig).unwrap();
    let pb0 = state.layout.axes[0].plot_box;

    // Zoom subplot 0 -> peer 1's xlim follows, while peer 1's ylim remains independent
    assert!(state.zoom_at(pb0.center_x(), pb0.center_y(), 0.5));
    let xl0 = state.current_spec.axes[0].config.xlim.unwrap();
    let xl1 = state.current_spec.axes[1].config.xlim.unwrap();
    let yl1 = state.current_spec.axes[1].config.ylim.unwrap();
    assert!((xl0.0 - 2.5).abs() < 1e-6 && (xl0.1 - 7.5).abs() < 1e-6);
    assert_eq!(xl1, xl0);
    assert_eq!(yl1, (0.0, 100.0));

    // Undo restores both axes in one atomic step
    assert!(state.undo_view());
    assert_eq!(state.current_spec.axes[0].config.xlim, Some((0.0, 10.0)));
    assert_eq!(state.current_spec.axes[1].config.xlim, Some((0.0, 10.0)));

    // 2. Implicit GridSpec share_y propagation when link_shared_grid_axes=true (default)
    let mut shared_fig = FigureSpec::subplots(1, 2);
    shared_fig
        .add_line(0, vec![0.0, 10.0], vec![0.0, 10.0], None)
        .unwrap();
    shared_fig
        .add_line(1, vec![0.0, 10.0], vec![0.0, 10.0], None)
        .unwrap();
    shared_fig.axes[0].set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
    shared_fig.axes[1].set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
    let mut shared_state = ViewerState::new(shared_fig).unwrap();
    let spb0 = shared_state.layout.axes[0].plot_box;
    assert!(shared_state.zoom_at(spb0.center_x(), spb0.center_y(), 0.5));
    assert_eq!(
        shared_state.current_spec.axes[1].config.ylim,
        shared_state.current_spec.axes[0].config.ylim
    );
}

#[test]
fn reactive_controls_route_slider_toggle_dropdown_and_keyframes() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0], vec![1.0, 2.0], Some("Wave"))
        .unwrap();
    fig.axes[0].set_xlim(0.0, 1.0).set_ylim(0.5, 10.0);

    let inter = fig.interactive_mut();
    inter.keyframes.push(KeyframeTrackSpec {
        id: "sim".to_string(),
        frames: vec![
            KeyframeStop {
                at: 0.0,
                key: None,
                label: None,
                series_deltas: vec![KeyframeSeriesDelta {
                    axes_id: 0,
                    series_index: 0,
                    x: None,
                    y: Some(vec![1.0, 2.0]),
                    z: None,
                    sizes: None,
                    c_values: None,
                    heights: None,
                    alpha: None,
                }],
                axes_deltas: Vec::new(),
                patch: Vec::new(),
            },
            KeyframeStop {
                at: 10.0,
                key: None,
                label: None,
                series_deltas: vec![KeyframeSeriesDelta {
                    axes_id: 0,
                    series_index: 0,
                    x: None,
                    y: Some(vec![3.0, 6.0]),
                    z: None,
                    sizes: None,
                    c_values: None,
                    heights: None,
                    alpha: None,
                }],
                axes_deltas: Vec::new(),
                patch: Vec::new(),
            },
        ],
        easing: KeyframeEasing::Linear,
        lock_bounds: true,
    });
    inter.controls.push(ControlSpec::Slider {
        id: "t".to_string(),
        label: "Time".to_string(),
        min: 0.0,
        max: 10.0,
        step: 0.5,
        value: 0.0,
        unit: Some("s".to_string()),
        format: None,
        play: None,
        bindings: vec![ControlBinding::KeyframeTrack {
            track_id: "sim".to_string(),
            interpolate: true,
        }],
        throttle_ms: 33,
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
        id: "show_wave".to_string(),
        label: "Show Wave".to_string(),
        value: true,
        bindings: vec![ControlBinding::SeriesVisibility {
            axes_id: 0,
            series_indices: vec![0],
            invert: false,
        }],
        host_callback: false,
    });
    inter.controls.push(ControlSpec::Dropdown {
        id: "mode".to_string(),
        label: "Mode".to_string(),
        options: vec![
            DropdownOption {
                value: "a".to_string(),
                label: "Alpha".to_string(),
            },
            DropdownOption {
                value: "b".to_string(),
                label: "Beta".to_string(),
            },
        ],
        selected: "a".to_string(),
        bindings: vec![ControlBinding::JsonPatchTemplate {
            ops: vec![plotato_core::PatchTemplateOp {
                op: "replace".to_string(),
                path: "/axes/0/config/title".to_string(),
                value: Some(plotato_core::PatchTemplateValue::Map {
                    cases: BTreeMap::from([
                        ("a".to_string(), serde_json::json!("Mode A")),
                        ("b".to_string(), serde_json::json!("Mode B")),
                    ]),
                    default: None,
                }),
            }],
            layout_invariant: true,
        }],
        host_callback: false,
    });

    let mut state = ViewerState::new(fig).unwrap();
    assert!(state.has_controls());

    // 1. Keyframe slider midpoint interpolation (lock_bounds=true -> DataOnlyLayoutInvariant)
    let eff = state
        .set_control_value("t", ParamValue::Number(5.0))
        .expect("slider update");
    assert_eq!(eff.tier, UpdateTier::DataOnlyLayoutInvariant);
    if let SeriesSpec::Line { y, .. } = &state.current_spec.axes[0].series[0] {
        assert!((y[0] - 2.0).abs() < 1e-6 && (y[1] - 4.0).abs() < 1e-6);
    } else {
        panic!("expected Line");
    }

    // 2. Series visibility toggle -> VisibilityOnly
    let eff = state
        .set_control_value("show_wave", ParamValue::Bool(false))
        .expect("visibility toggle");
    assert_eq!(eff.tier, UpdateTier::VisibilityOnly);
    if let SeriesSpec::Line { alpha, .. } = &state.current_spec.axes[0].series[0] {
        assert_eq!(*alpha, 0.0);
    }

    // 3. Axis scale toggle -> FullLayoutAndRebuild
    let eff = state
        .set_control_value("log_y", ParamValue::Bool(true))
        .expect("scale toggle");
    assert_eq!(eff.tier, UpdateTier::FullLayoutAndRebuild);
    assert!(matches!(
        state.current_spec.axes[0].config.yscale,
        ScaleKind::Log { .. }
    ));

    // 4. Dropdown JSON patch template -> DataOnlyLayoutInvariant
    let eff = state
        .set_control_value("mode", ParamValue::Text("b".to_string()))
        .expect("dropdown update");
    assert_eq!(eff.tier, UpdateTier::DataOnlyLayoutInvariant);
    assert_eq!(
        state.current_spec.axes[0].config.title.as_deref(),
        Some("Mode B")
    );
}

#[test]
fn nearest_data_point_scans_all_five_series_kinds() {
    let mut fig = FigureSpec::subplots(1, 2);
    let c = Color::from_hex("#2b5b84").unwrap();
    fig.add_line(0, vec![1.0, 2.0], vec![1.0, 2.0], Some("LineA"))
        .unwrap();
    fig.axes[0].add_series(SeriesSpec::Scatter {
        x: vec![4.0],
        y: vec![4.0],
        sizes: vec![20.0],
        color: c,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: MarkerShape::Circle,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        label: None,
        zorder: 2,
        source_len: None,
        source_indices: None,
    });
    fig.axes[0].add_series(SeriesSpec::Bar {
        positions: vec![6.0],
        heights: vec![3.0],
        bottoms: Some(vec![1.5]),
        width: 0.8,
        horizontal: false,
        color: c,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        label: Some("VertBar".to_string()),
        category_labels: None,
        hatch: Default::default(),
        zorder: 2,
    });
    fig.axes[0].add_series(SeriesSpec::Bar {
        positions: vec![8.0],
        heights: vec![2.5],
        bottoms: Some(vec![5.0]),
        width: 0.8,
        horizontal: true,
        color: c,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        label: Some("HorizBar".to_string()),
        category_labels: None,
        hatch: Default::default(),
        zorder: 2,
    });
    fig.axes[0].add_series(SeriesSpec::ErrorBar {
        x: vec![2.5],
        y: vec![7.5],
        xerr: None,
        yerr: Some(vec![0.4]),
        color: c,
        linewidth: 1.5,
        capsize: 3.0,
        xerr_low: None,
        yerr_low: None,
        ecolor: None,
        elinewidth: None,
        capthick: None,
        marker: MarkerShape::Circle,
        markersize: 4.0,
        alpha: 1.0,
        label: Some("ErrSeries".to_string()),
        zorder: 2,
    });
    fig.axes[0].add_series(SeriesSpec::Stem {
        x: vec![9.0],
        y: vec![2.0],
        baseline: 0.0,
        line_color: c,
        marker_color: c,
        linewidth: 1.2,
        markersize: 5.0,
        alpha: 1.0,
        label: Some("StemSeries".to_string()),
        zorder: 2,
    });
    fig.axes[0].set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
    fig.add_line(1, vec![5.0], vec![5.0], Some("OtherSubplot"))
        .unwrap();
    fig.axes[1].set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);

    let state = ViewerState::new(fig).unwrap();
    assert_eq!(
        state
            .nearest_data_point(0, 2.05, 1.98, 10.0, 10.0)
            .unwrap()
            .series_label
            .as_deref(),
        Some("LineA")
    );
    assert_eq!(
        state
            .nearest_data_point(0, 4.1, 4.0, 10.0, 10.0)
            .unwrap()
            .format_readout(),
        "series 1[0]: (4.0000, 4.0000)"
    );
    assert_eq!(
        state
            .nearest_data_point(0, 6.0, 4.55, 10.0, 10.0)
            .unwrap()
            .y,
        4.5
    );
    assert_eq!(
        state
            .nearest_data_point(0, 7.55, 8.0, 10.0, 10.0)
            .unwrap()
            .x,
        7.5
    );
    assert!(state.nearest_data_point(0, 5.0, 5.0, 10.0, 10.0).is_none());
    assert!(state.nearest_data_point(1, 5.0, 5.0, 10.0, 10.0).is_some());
}

#[test]
fn spatial_hover_index_matches_exact_bruteforce_for_large_scatter_and_monotonic_line() {
    let mut fig = FigureSpec::subplots(1, 2);
    let n = 1_500usize;
    let mut seed = 1337u64;
    let mut next_f = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 10.0
    };
    let mut sx = Vec::with_capacity(n);
    let mut sy = Vec::with_capacity(n);
    for _ in 0..n {
        sx.push(next_f());
        sy.push(next_f());
    }
    fig.axes_mut(0).unwrap().add_series(SeriesSpec::Scatter {
        x: sx.clone(),
        y: sy.clone(),
        sizes: vec![8.0],
        color: Color::rgb(0.2, 0.4, 0.8),
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: MarkerShape::Circle,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        label: Some("GridScatter".to_string()),
        zorder: 1,
        source_len: None,
        source_indices: None,
    });
    fig.axes[0].set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);

    let lx: Vec<f64> = (0..n).map(|i| (i as f64) * 10.0 / (n - 1) as f64).collect();
    let ly: Vec<f64> = lx.iter().map(|&v| 5.0 + 3.0 * v.sin()).collect();
    fig.add_line(1, lx.clone(), ly.clone(), Some("MonoLine"))
        .unwrap();
    fig.axes[1].set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);

    let mut state = ViewerState::new(fig).unwrap();

    // Brute-force oracle
    let brute = |xs: &[f64], ys: &[f64], qx: f64, qy: f64, tol: f64| -> Option<(usize, f64)> {
        let mut best: Option<(usize, f64)> = None;
        for i in 0..xs.len() {
            let d = ((xs[i] - qx) / 10.0).hypot((ys[i] - qy) / 10.0);
            if d <= tol && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((i, d));
            }
        }
        best
    };

    for q in 0..40 {
        let qx = ((q * 29) % 100) as f64 * 0.1;
        let qy = ((q * 61) % 100) as f64 * 0.1;
        let got0 = state.nearest_data_point_within(0, qx, qy, 10.0, 10.0, 0.05);
        let exp0 = brute(&sx, &sy, qx, qy, 0.05);
        assert_eq!(got0.as_ref().map(|h| h.point_index), exp0.map(|(i, _)| i));

        let lqy = 5.0 + 3.0 * qx.sin() + if q % 3 == 0 { 0.02 } else { 2.0 };
        let got1 = state.nearest_data_point_within(1, qx, lqy, 10.0, 10.0, 0.04);
        let exp1 = brute(&lx, &ly, qx, lqy, 0.04);
        assert_eq!(got1.as_ref().map(|h| h.point_index), exp1.map(|(i, _)| i));
    }

    // Repeated cursor move at identical coords reports unchanged on second call
    let pb0 = state.layout.axes[0].plot_box;
    assert!(state.update_cursor_changed(pb0.center_x(), pb0.center_y()));
    assert!(!state.update_cursor_changed(pb0.center_x(), pb0.center_y()));
}
