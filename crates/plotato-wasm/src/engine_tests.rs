//! Native unit tests for the stateful interactive engine, RFC 6902 patches,
//! client-side Datashader aggregation, bidirectional brushing, and Geo/Taylor/3D embeds.

use crate::{
    ClientDatashadeOptions, EmbedHtmlOptions, PlotatoEngine, WasmError, apply_patch_svg_json,
    datashade_scatter, datashade_scatter_detailed, render_embed_html,
    render_embed_html_with_options,
};
use plotato_core::{AxesProjection, Camera3D, FigureSpec, SeriesSpec};
use plotato_geo::GeoProjection;
use plotato_style::Color;
use serde_json::json;
use std::time::Instant;

fn sample_scatter_figure() -> FigureSpec {
    let mut fig = FigureSpec::subplots(1, 2);
    fig.add_scatter(
        0,
        vec![0.0, 1.0, 2.0, 3.0, 4.0],
        vec![0.0, 2.0, 4.0, 6.0, 8.0],
        Some("Panel A"),
    )
    .unwrap();
    fig.add_scatter(
        1,
        vec![10.0, 20.0, 30.0, 40.0, 50.0],
        vec![5.0, 4.0, 3.0, 2.0, 1.0],
        Some("Panel B"),
    )
    .unwrap();
    fig.axes[0].set_title("Scatter A");
    fig.axes[1].set_title("Scatter B");
    fig
}

#[test]
fn rfc6902_patch_updates_figure_and_rerenders_cleanly() {
    let fig = sample_scatter_figure();
    let json_in = fig.to_json().unwrap();
    let mut engine = PlotatoEngine::from_json(&json_in).unwrap();

    let svg_before = engine.render_svg().unwrap();
    assert!(svg_before.contains("Scatter A"));

    // Replace title, add suptitle, append a point, and remove a point atomically
    let patch = json!([
        { "op": "replace", "path": "/axes/0/config/title", "value": "Patched Title" },
        { "op": "replace", "path": "/suptitle", "value": "Incremental Update" },
        { "op": "add", "path": "/axes/0/series/0/Scatter/x/-", "value": 5.0 },
        { "op": "add", "path": "/axes/0/series/0/Scatter/y/-", "value": 10.0 },
        { "op": "remove", "path": "/axes/0/series/0/Scatter/x/0" },
        { "op": "remove", "path": "/axes/0/series/0/Scatter/y/0" }
    ])
    .to_string();

    let update = engine.apply_patch(&patch).unwrap();
    assert_eq!(update.patch_count, 6);
    assert!(update.svg.starts_with("<svg "));
    assert!(update.svg.contains("Patched Title"));
    assert!(update.svg.contains("Incremental Update"));
    assert!(!update.svg.contains("Scatter A"));
    assert_ne!(svg_before, update.svg);

    // Verify standalone helper matches
    let one_shot = apply_patch_svg_json(&json_in, &patch).unwrap();
    assert_eq!(one_shot, update.svg);

    // Invalid patch (mismatched lengths) fails validation and leaves previous state intact
    let bad_patch = json!([
        { "op": "replace", "path": "/axes/0/config/title", "value": "Broken" },
        { "op": "remove", "path": "/axes/0/series/0/Scatter/x/0" }
    ])
    .to_string();
    assert!(engine.apply_patch(&bad_patch).is_err());
    assert!(engine.render_svg().unwrap().contains("Patched Title"));
}

#[test]
fn rfc6902_incremental_patch_low_latency_benchmark() {
    let mut fig = FigureSpec::subplots(1, 1);
    let n = 400;
    let xs: Vec<f64> = (0..n).map(|i| i as f64 * 0.05).collect();
    let ys: Vec<f64> = xs.iter().map(|x| x.sin()).collect();
    fig.add_line(0, xs, ys, Some("Signal")).unwrap();

    let mut engine = PlotatoEngine::from_spec(fig).unwrap();
    // Warm up layout and renderer
    let warm_patch = json!([
        { "op": "replace", "path": "/axes/0/config/title", "value": "Frame 0" }
    ])
    .to_string();
    let _ = engine.apply_patch(&warm_patch).unwrap();

    let iterations = 20usize;
    let start = Instant::now();
    for i in 1..=iterations {
        let patch = json!([
            { "op": "replace", "path": "/axes/0/config/title", "value": format!("Frame {i}") },
            { "op": "replace", "path": "/axes/0/series/0/Line/y/0", "value": (i as f64 * 0.1).cos() }
        ])
        .to_string();
        let out = engine.apply_patch(&patch).unwrap();
        assert!(out.svg.contains(&format!("Frame {i}")));
    }
    let elapsed = start.elapsed();
    let avg_ms = elapsed.as_secs_f64() * 1000.0 / (iterations as f64);
    // Generous ceiling for debug builds on shared CI runners while catching regressions
    assert!(
        avg_ms < 250.0,
        "RFC 6902 patch + SVG re-render average latency too slow: {avg_ms:.2} ms"
    );
}

#[test]
fn client_datashader_bins_large_point_cloud_into_rgba_buffer() {
    let n = 50_000usize;
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    let mut state: u64 = 0x1234_5678_9abc_def0;
    for _ in 0..n {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let u = ((state >> 33) as f64) / (u32::MAX as f64);
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let v = ((state >> 33) as f64) / (u32::MAX as f64);
        xs.push((u - 0.5) * 4.0);
        ys.push((v - 0.5) * 4.0);
    }

    let width = 128;
    let height = 96;
    let rgba = datashade_scatter(&xs, &ys, width, height, "viridis").unwrap();
    assert_eq!(rgba.len(), width * height * 4);
    let non_empty_pixels = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[3] > 0)
        .count();
    assert!(
        non_empty_pixels > 1000,
        "expected populated density raster, got only {non_empty_pixels} opaque pixels"
    );

    // Explicit bounds + log transfer + spreading
    let detailed = datashade_scatter_detailed(
        &xs,
        &ys,
        64,
        64,
        "fire",
        &ClientDatashadeOptions {
            how: "log".to_string(),
            x_range: Some([-1.0, 1.0]),
            y_range: Some([-1.0, 1.0]),
            spread_px: 1,
            ..ClientDatashadeOptions::default()
        },
    )
    .unwrap();
    assert_eq!(detailed.rgba.len(), 64 * 64 * 4);
    assert_eq!(detailed.x_bounds, [-1.0, 1.0]);
    assert_eq!(detailed.y_bounds, [-1.0, 1.0]);
    assert!(detailed.total_binned > 5000);
    assert!(detailed.total_binned < n as u64);

    // Invalid colormap rejected cleanly
    assert!(datashade_scatter(&xs[..10], &ys[..10], 16, 16, "not_a_cmap").is_err());
}

#[test]
fn hit_test_bidirectional_brushing_and_viewport_updates() {
    let mut engine = PlotatoEngine::from_spec(sample_scatter_figure()).unwrap();
    engine.set_linked_brush(true);

    let pb0 = engine.layout().axes[0].plot_box;
    let cx0 = pb0.x + 0.5 * pb0.width;
    let cy0 = pb0.y + 0.5 * pb0.height;

    // Hit-test near center of Panel A -> snaps to middle point (2.0, 4.0), index 2
    let hit = engine.hit_test(cx0, cy0, None).expect("hit inside panel A");
    assert_eq!(hit.axes_id, 0);
    assert_eq!(hit.projection, "cartesian");
    assert!(hit.snapped);
    assert_eq!(hit.series_idx, Some(0));
    assert_eq!(hit.point_idx, Some(2));
    assert!((hit.data_x - 2.0).abs() < 1e-6);
    assert!((hit.data_y - 4.0).abs() < 1e-6);

    // Data-space rectangular brush selects indices 1, 2, 3 and links Panel B (same length 5)
    let sel = engine.select_box_data(0, 0.8, 3.2, 1.5, 6.5).unwrap();
    assert_eq!(sel.axes_id, Some(0));
    assert_eq!(sel.mode, "box");
    assert_eq!(sel.indices, vec![1, 2, 3]);
    assert_eq!(sel.points.len(), 3);
    assert_eq!(sel.linked_axes, vec![0, 1]);
    let bounds = sel.data_bounds.expect("data_bounds present");
    assert!(bounds.xmin <= 1.0 && bounds.xmax >= 3.0);
    assert!(bounds.ymin <= 2.0 && bounds.ymax >= 6.0);

    // Clear selection resets active brush state
    let cleared = engine.clear_selection();
    assert_eq!(cleared.mode, "clear");
    assert!(cleared.indices.is_empty());
    assert!(engine.selection().is_none());

    // Zoom and pan update viewport bounds and re-render SVG
    let zoomed = engine.zoom_viewport(0, 2.0, cx0, cy0).unwrap();
    assert_eq!(zoomed.axes_id, 0);
    assert!(!zoomed.reset);
    assert!(zoomed.svg.starts_with("<svg "));
    let span_after = zoomed.xlim[1] - zoomed.xlim[0];
    assert!(
        span_after < 3.0,
        "expected zoomed span < 3.0, got {span_after}"
    );

    let panned = engine.pan_viewport(0, 20.0, -10.0).unwrap();
    assert_ne!(panned.xlim, zoomed.xlim);

    let reset = engine.reset_viewport(Some(0)).unwrap();
    assert_eq!(reset.len(), 1);
    assert!(reset[0].reset);
    assert!(reset[0].xlim[1] - reset[0].xlim[0] > span_after);
}

#[test]
fn geo_adaptive_embed_unproject_and_zoom() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.suptitle = Some("World Cities".into());
    let ax = fig.axes_mut(0).unwrap();
    ax.set_title("Mercator Cities");
    ax.projection = AxesProjection::Geo {
        projection: GeoProjection::PlateCarree,
        show_coastlines: true,
        show_graticules: true,
        ocean_color: None,
        land_color: None,
        show_borders: false,
        show_rivers: false,
        center_lon: 0.0,
        lonlim: None,
        latlim: None,
        boundinglat: None,
        lon_step: None,
        lat_step: None,
        show_labels: true,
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
    fig.add_scatter(
        0,
        vec![-74.0, 2.35, 139.69],
        vec![40.71, 48.85, 35.68],
        Some("Cities"),
    )
    .unwrap();

    // Adaptive embed enabled for Geo with outer chrome tagged and geo metadata emitted
    let html = render_embed_html(&fig).unwrap();
    assert!(html.contains("data-adaptive=\"1\""));
    assert!(html.contains("plt-chrome-stroke"));
    assert!(html.contains("plt-chrome-text"));
    assert!(html.contains("\"projection_name\":\"plate_carree\""));
    assert!(html.contains("\"lonlat\""));

    // Stateful engine unproject_geo, hit_test geo readout, and Geo zoom
    let mut engine = PlotatoEngine::from_spec(fig).unwrap();
    let pb = engine.layout().axes[0].plot_box;
    let center_geo = engine
        .unproject_geo(0, pb.center_x(), pb.center_y())
        .unwrap()
        .expect("center unprojects to lon/lat");
    assert!(center_geo.lon.abs() < 5.0);
    assert!(center_geo.lat.abs() < 5.0);

    let hit = engine
        .hit_test(pb.center_x(), pb.center_y(), Some(5.0))
        .expect("geo hit");
    assert_eq!(hit.projection, "geo");
    assert!(hit.geo.is_some());

    let zoomed = engine
        .zoom_viewport(0, 2.0, pb.center_x(), pb.center_y())
        .unwrap();
    let lonlim = zoomed.lonlim.expect("geo zoom updates lonlim");
    let latlim = zoomed.latlim.expect("geo zoom updates latlim");
    assert!((lonlim[1] - lonlim[0]) < 200.0);
    assert!((latlim[1] - latlim[0]) < 100.0);
}

#[test]
fn taylor_adaptive_embed_and_correlation_std_readout() {
    let mut fig = FigureSpec::subplots(1, 1);
    let ax = fig.axes_mut(0).unwrap();
    ax.set_title("Model Skill");
    ax.projection = AxesProjection::Taylor {
        quadrant: 1,
        std_max: Some(2.0),
        ref_std: Some(1.0),
        show_rmsd: true,
        corr_ticks: Vec::new(),
        theta_unit: None,
        corr_label: Some("Correlation".into()),
    };
    // Model with std=1.2, corr=0.8 -> x = 0.96, y = 0.72
    let target_std = 1.2_f64;
    let target_corr = 0.8_f64;
    let tx = target_std * target_corr;
    let ty = target_std * (1.0 - target_corr * target_corr).sqrt();
    fig.add_scatter(0, vec![tx], vec![ty], Some("Model A"))
        .unwrap();

    // Adaptive embed enabled for Taylor with taylor metadata & outer chrome tagged
    let html = render_embed_html(&fig).unwrap();
    assert!(html.contains("data-adaptive=\"1\""));
    assert!(html.contains("\"projection\":\"taylor\""));
    assert!(html.contains("\"ref_std\":1.0"));
    assert!(html.contains("plt-chrome-stroke"));
    assert!(html.contains("plt-chrome-text"));

    // Stateful engine taylor_readout and hit_test snap
    let engine = PlotatoEngine::from_spec(fig).unwrap();
    let rect = plotato_export_svg::taylor_diagram_rect(engine.layout().axes[0].plot_box, 1);
    let sx = rect.x + (tx / 2.0) * rect.width;
    let sy = rect.y + (1.0 - ty / 2.0) * rect.height;

    let readout = engine
        .taylor_readout(0, sx, sy)
        .unwrap()
        .expect("taylor readout");
    assert!((readout.std - target_std).abs() < 1e-4);
    assert!((readout.corr - target_corr).abs() < 1e-4);
    let expected_rmsd = (target_std * target_std + 1.0 - 2.0 * target_std * target_corr).sqrt();
    assert!((readout.rmsd.unwrap() - expected_rmsd).abs() < 1e-4);

    let hit = engine.hit_test(sx, sy, None).expect("taylor hit");
    assert_eq!(hit.projection, "taylor");
    assert!(hit.snapped);
    let h_tr = hit.taylor.expect("taylor hit readout");
    assert!((h_tr.corr - target_corr).abs() < 1e-4);
}

#[test]
fn three_d_adaptive_embed_and_stateful_orbit() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.suptitle = Some("3D Surface".into());
    fig.axes[0].projection = AxesProjection::ThreeD(Camera3D {
        elev_deg: 25.0,
        azim_deg: -45.0,
        distance: 2.6,
        fov_deg: 35.0,
        orthographic: false,
    });
    fig.axes[0].add_series(SeriesSpec::Line3D {
        x: vec![0.0, 1.0, 2.0],
        y: vec![0.0, 1.0, 0.5],
        z: vec![0.0, 0.8, 0.2],
        color: Color::rgb(0.2, 0.4, 0.8),
        linewidth: 1.5,
        alpha: 1.0,
        label: Some("Orbit Path".into()),
    });

    // Adaptive embed enabled for 3D and exposes __plotatoSetCamera3d hook
    let html = render_embed_html_with_options(&fig, &EmbedHtmlOptions::default()).unwrap();
    assert!(html.contains("data-adaptive=\"1\""));
    assert!(html.contains("__plotatoSetCamera3d"));

    let mut engine = PlotatoEngine::from_spec(fig).unwrap();
    let svg0 = engine.render_svg().unwrap();
    let ev = engine.orbit_3d(0, 55.0, 110.0, Some(3.2)).unwrap();
    assert_eq!(ev.axes_id, 0);
    assert!((ev.camera.elev_deg - 55.0).abs() < 1e-9);
    assert!((ev.camera.azim_deg - 110.0).abs() < 1e-9);
    assert!((ev.camera.distance - 3.2).abs() < 1e-9);
    assert!(ev.svg.starts_with("<svg "));
    assert_ne!(ev.svg, svg0);

    // Reset restores initial camera angles
    let _ = engine.reset_viewport(Some(0)).unwrap();
    let pb = engine.layout().axes[0].plot_box;
    let hit = engine
        .hit_test(pb.center_x(), pb.center_y(), None)
        .expect("3D hit");
    let cam = hit.camera_3d.expect("3D camera snapshot");
    assert!((cam.elev_deg - 25.0).abs() < 1e-9);
    assert!((cam.azim_deg - (-45.0)).abs() < 1e-9);

    // Invalid axes / projection errors
    assert!(matches!(
        engine.unproject_geo(0, 10.0, 10.0),
        Err(WasmError::InvalidProjection {
            expected: "Geo",
            ..
        })
    ));
}

#[test]
fn transition_spec_and_patch_step_cancel_and_complete() {
    let mut fig0 = FigureSpec::subplots(1, 1);
    fig0.suptitle = Some("State A".into());
    fig0.axes[0].set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
    fig0.add_line(0, vec![0.0, 5.0, 10.0], vec![1.0, 2.0, 3.0], Some("Wave"))
        .unwrap();

    let mut fig1 = FigureSpec::subplots(1, 1);
    fig1.suptitle = Some("State B".into());
    fig1.axes[0].set_xlim(0.0, 20.0).set_ylim(0.0, 20.0);
    fig1.add_line(
        0,
        vec![0.0, 10.0, 20.0],
        vec![5.0, 10.0, 15.0],
        Some("Wave"),
    )
    .unwrap();

    let mut engine = PlotatoEngine::from_spec(fig0).unwrap();
    assert!(!engine.is_transitioning());

    // Invalid easing / duration rejected cleanly
    assert!(matches!(
        engine.begin_transition_spec(&fig1.to_json().unwrap(), 300.0, "bogus"),
        Err(WasmError::InvalidTransition(_))
    ));
    assert!(matches!(
        engine.begin_transition_spec(&fig1.to_json().unwrap(), -10.0, "linear"),
        Err(WasmError::InvalidTransition(_))
    ));

    // Spec transition with cubicInOut easing
    engine
        .begin_transition_spec(&fig1.to_json().unwrap(), 400.0, "cubicInOut")
        .unwrap();
    assert!(engine.is_transitioning());

    let f_mid = engine.step_transition(200.0).unwrap();
    assert!(!f_mid.done);
    assert_eq!(f_mid.state, "running");
    assert!((f_mid.progress - 0.5).abs() < 1e-9);
    assert!((f_mid.eased_progress - 0.5).abs() < 1e-9);
    assert!(f_mid.svg.starts_with("<svg "));
    assert_eq!(engine.spec().axes[0].config.xlim, Some((0.0, 15.0)));

    let f_end = engine.step_transition(400.0).unwrap();
    assert!(f_end.done);
    assert_eq!(f_end.state, "completed");
    assert_eq!(f_end.progress, 1.0);
    assert!(!engine.is_transitioning());
    assert!(f_end.svg.contains("State B"));
    assert_eq!(engine.spec().axes[0].config.xlim, Some((0.0, 20.0)));

    // Stepping when idle returns idle frame cleanly
    let f_idle = engine.step_transition(50.0).unwrap();
    assert!(f_idle.done);
    assert_eq!(f_idle.state, "idle");

    // JSON Patch transition + mid-flight cancellation
    let patch = json!([
        { "op": "replace", "path": "/suptitle", "value": "State C" },
        { "op": "replace", "path": "/axes/0/series/0/Line/y/0", "value": 9.0 }
    ])
    .to_string();
    engine
        .begin_transition_patch(&patch, 200.0, "quadOut")
        .unwrap();
    assert!(engine.is_transitioning());
    let f_p = engine.step_transition(100.0).unwrap();
    assert!(!f_p.done);
    // quadOut(0.5) = 0.75 => y[0] = 5.0 + (9.0 - 5.0) * 0.75 = 8.0
    match &engine.spec().axes[0].series[0] {
        SeriesSpec::Line { y, .. } => assert!((y[0] - 8.0).abs() < 1e-6),
        other => panic!("expected Line, got {other:?}"),
    }
    engine.cancel_transition();
    assert!(!engine.is_transitioning());
    // Kept at cancelled intermediate state (not snapped to target)
    assert_eq!(engine.spec().suptitle.as_deref(), Some("State C"));
}

#[test]
fn mark_hit_test_coordinate_inversion_and_svg_annotations() {
    use plotato_core::ScaleKind;

    let mut fig = FigureSpec::subplots(1, 2);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    // Axes 0: Log-y line + scatter + errorbar
    fig.axes[0].config.yscale = ScaleKind::Log { base: 10.0 };
    fig.axes[0].set_xlim(0.0, 10.0).set_ylim(1.0, 1000.0);
    fig.add_line(
        0,
        vec![1.0, 5.0, 9.0],
        vec![10.0, 100.0, 1000.0],
        Some("Curve"),
    )
    .unwrap();
    fig.add_scatter(0, vec![2.0, 6.0], vec![20.0, 200.0], Some("Samples"))
        .unwrap();

    // Axes 1: Horizontal bar + histogram + area + stem
    fig.axes[1].add_series(SeriesSpec::Bar {
        positions: vec![0.0, 1.0],
        heights: vec![4.0, 9.0],
        bottoms: None,
        width: 0.6,
        horizontal: true,
        color: Color::rgb(0.2, 0.5, 0.8),
        edgecolor: None,
        edgewidth: 0.5,
        alpha: 1.0,
        label: Some("HBars".into()),
        category_labels: None,
        hatch: plotato_style::HatchPattern::None,
        zorder: 1,
    });
    fig.axes[1].add_series(SeriesSpec::Stem {
        x: vec![2.0, 5.0],
        y: vec![0.2, 0.8],
        baseline: 0.0,
        line_color: Color::BLACK,
        marker_color: Color::BLACK,
        linewidth: 1.0,
        markersize: 4.0,
        alpha: 1.0,
        label: Some("Stems".into()),
        zorder: 2,
    });
    fig.axes[1].add_series(SeriesSpec::FillBetween {
        x: vec![0.0, 5.0, 10.0],
        y1: vec![-1.0, -1.0, -1.0],
        y2: vec![-0.5, -0.5, -0.5],
        color: Color::rgb(0.4, 0.7, 0.3),
        alpha: 0.4,
        edgecolor: None,
        edgewidth: 0.5,
        label: Some("Band".into()),
        hatch: plotato_style::HatchPattern::None,
        zorder: 0,
    });

    let engine = PlotatoEngine::from_spec(fig).unwrap();

    // Coordinate round-trip on log-y axes
    let (px, py) = engine.data_to_screen(0, 6.0, 200.0).unwrap();
    let (rx, ry) = engine.screen_to_data(0, px, py).unwrap();
    assert!((rx - 6.0).abs() < 1e-6);
    assert!((ry - 200.0).abs() < 1e-5);

    // Hit scatter point on log axes
    let hit_sc = engine.hit_test_mark(px, py, Some(10.0)).unwrap();
    assert_eq!(hit_sc.axes_id, 0);
    assert_eq!(hit_sc.series_index, 1);
    assert_eq!(hit_sc.series_kind, "scatter");
    assert_eq!(hit_sc.series_label.as_deref(), Some("Samples"));
    assert_eq!(hit_sc.point_index, 1);
    assert!(hit_sc.distance_px < 1e-6);

    // Hit horizontal bar interior -> distance 0.0
    let (bx, by) = engine.data_to_screen(1, 5.0, 1.0).unwrap();
    let hit_barh = engine.hit_test_mark(bx, by, Some(4.0)).unwrap();
    assert_eq!(hit_barh.axes_id, 1);
    assert_eq!(hit_barh.series_kind, "barh");
    assert_eq!(hit_barh.point_index, 1);
    assert_eq!(hit_barh.distance_px, 0.0);
    assert_eq!(hit_barh.value, Some(9.0));

    // Hit FillBetween area band
    let (ax_px, ax_py) = engine.data_to_screen(1, 5.0, -0.75).unwrap();
    let hit_area = engine.hit_test_mark(ax_px, ax_py, Some(6.0)).unwrap();
    assert_eq!(hit_area.series_kind, "area");
    assert_eq!(hit_area.series_label.as_deref(), Some("Band"));

    // Verify additive data-plotato-* SVG group annotations & embed custom events
    let embed_html = engine.render_embed_html().unwrap();
    assert!(
        embed_html.contains(
            "data-plotato-axes=\"0\" data-plotato-series=\"0\" data-plotato-kind=\"line\""
        )
    );
    assert!(embed_html.contains(
        "data-plotato-axes=\"0\" data-plotato-series=\"1\" data-plotato-kind=\"scatter\""
    ));
    assert!(
        embed_html.contains(
            "data-plotato-axes=\"1\" data-plotato-series=\"0\" data-plotato-kind=\"barh\""
        )
    );
    assert!(
        embed_html.contains(
            "data-plotato-axes=\"1\" data-plotato-series=\"1\" data-plotato-kind=\"stem\""
        )
    );
    assert!(
        embed_html.contains(
            "data-plotato-axes=\"1\" data-plotato-series=\"2\" data-plotato-kind=\"area\""
        )
    );
    // Existing data-mp-* attributes preserved
    assert!(embed_html.contains("data-mp-series-ax=\"0\" data-mp-series-idx=\"0\""));
    // Embed runtime dispatches plotato:click, plotato:hover, and plotato:drag
    assert!(embed_html.contains("plotato:click"));
    assert!(embed_html.contains("plotato:hover"));
    assert!(embed_html.contains("plotato:drag"));
}

#[test]
fn engine_set_control_value_drives_reactive_runtime_and_chains_transitions() {
    use plotato_core::{
        ControlBinding, ControlSpec, KeyframeAxesDelta, KeyframeEasing, KeyframeSeriesDelta,
        KeyframeStop, KeyframeTrackSpec,
    };

    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 2.0], Some("Wave"))
        .unwrap();
    {
        let inter = fig.interactive_mut();
        inter.keyframes.push(KeyframeTrackSpec {
            id: "wave".to_string(),
            easing: KeyframeEasing::Linear,
            lock_bounds: true,
            frames: vec![
                KeyframeStop {
                    at: 0.0,
                    key: None,
                    label: None,
                    series_deltas: vec![KeyframeSeriesDelta {
                        axes_id: 0,
                        series_index: 0,
                        x: None,
                        y: Some(vec![0.0, 1.0, 2.0]),
                        z: None,
                        sizes: None,
                        c_values: None,
                        heights: None,
                        alpha: None,
                    }],
                    axes_deltas: vec![KeyframeAxesDelta {
                        axes_id: 0,
                        xlim: None,
                        ylim: Some((0.0, 10.0)),
                        title: Some("t=0".to_string()),
                        camera: None,
                    }],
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
                        y: Some(vec![4.0, 5.0, 6.0]),
                        z: None,
                        sizes: None,
                        c_values: None,
                        heights: None,
                        alpha: None,
                    }],
                    axes_deltas: vec![KeyframeAxesDelta {
                        axes_id: 0,
                        xlim: None,
                        ylim: Some((0.0, 10.0)),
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
    }

    let mut engine = PlotatoEngine::from_spec(fig).unwrap();
    assert_eq!(engine.get_control_state().get("t"), Some(&json!(0.0)));

    // Immediate update (transition_ms = None)
    let upd = engine.set_control_value("t", "5.0", None, None).unwrap();
    assert_eq!(upd.control_id, "t");
    assert_eq!(upd.value, json!(5.0));
    assert!(!upd.transitioning);
    assert_eq!(upd.tier, "data_only_layout_invariant");
    assert!(upd.svg.starts_with("<svg "));
    if let SeriesSpec::Line { y, .. } = &engine.spec().axes[0].series[0] {
        assert!((y[0] - 2.0).abs() < 1e-6);
        assert!((y[2] - 4.0).abs() < 1e-6);
    } else {
        panic!("expected Line series");
    }

    // Smoothly chained transition (transition_ms > 0)
    let anim = engine
        .set_control_value("t", "10.0", Some(200.0), Some("linear"))
        .unwrap();
    assert!(anim.transitioning);
    assert!(engine.is_transitioning());
    let mid = engine.step_transition(100.0).unwrap();
    assert!(!mid.done);
    if let SeriesSpec::Line { y, .. } = &engine.spec().axes[0].series[0] {
        assert!((y[0] - 3.0).abs() < 1e-6);
    }
    let fin = engine.step_transition(200.0).unwrap();
    assert!(fin.done);
    assert!(!engine.is_transitioning());
    assert!(fin.svg.contains("t=10"));
}

#[test]
fn engine_set_viewport_and_orbit_3d_propagate_axis_and_camera_links() {
    use plotato_core::{AxisLinkSpec, CameraLinkSpec};

    // 2D AxisLink propagation (explicit X-only link with implicit grid sharing disabled)
    let mut fig2d = sample_scatter_figure();
    fig2d.interactive_mut().layout.link_shared_grid_axes = false;
    fig2d.interactive_mut().axis_links.push(AxisLinkSpec {
        id: "sync_x".to_string(),
        axes_ids: vec![0, 1],
        link_x: true,
        link_y: false,
    });
    let mut eng2d = PlotatoEngine::from_spec(fig2d).unwrap();
    let _ = eng2d.set_viewport(0, 1.0, 3.0, 0.0, 6.0).unwrap();
    assert_eq!(eng2d.spec().axes[0].config.xlim, Some((1.0, 3.0)));
    assert_eq!(eng2d.spec().axes[1].config.xlim, Some((1.0, 3.0)));
    assert_eq!(eng2d.spec().axes[1].config.ylim, None);

    // 3D CameraLink propagation
    let mut fig3d = FigureSpec::subplots(1, 2);
    fig3d.axes[0].projection = AxesProjection::ThreeD(Camera3D::default());
    fig3d.axes[1].projection = AxesProjection::ThreeD(Camera3D::default());
    fig3d.interactive_mut().camera_links.push(CameraLinkSpec {
        id: "sync_cam".to_string(),
        axes_ids: vec![0, 1],
        sync_distance: true,
        sync_fov: false,
    });
    let mut eng3d = PlotatoEngine::from_spec(fig3d).unwrap();
    let _ = eng3d.orbit_3d(0, 42.0, -70.0, Some(3.2)).unwrap();
    if let AxesProjection::ThreeD(cam1) = &eng3d.spec().axes[1].projection {
        assert!((cam1.elev_deg - 42.0).abs() < 1e-6);
        assert!((cam1.azim_deg - (-70.0)).abs() < 1e-6);
        assert!((cam1.distance - 3.2).abs() < 1e-6);
    } else {
        panic!("expected ThreeD projection on axes 1");
    }
}
