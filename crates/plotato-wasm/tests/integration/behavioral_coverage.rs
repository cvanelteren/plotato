use std::str::FromStr;

use plotato_core::{
    AxesProjection, BackendKind, BoxGroupData, Camera3D, ColorNorm, ColorbarExtend, FigureSpec,
    GeoProjection, Interpolation, PolarConfig, RenderBackend, RenderOptions, RenderOutput,
    SeriesSpec, ViolinGroupData,
};
use plotato_style::{Color, HatchPattern, MarkerShape};
use plotato_wasm::{
    Easing, HtmlBackend, JsonPatchOp, PatchError, PlotatoEngine, WasmError, apply_json_patch,
    interpolate_specs, lerp_color_linear_rgb, orbit_3d_svg_json, parse_json_pointer,
    render_embed_html_json, render_interactive_html, render_interactive_html_json, render_svg_json,
    series_kind_name, solve_layout_from_json,
};
use serde_json::{Value, json};

#[test]
fn easing_curves_and_color_lerp_satisfy_boundary_and_parsing_invariants() {
    let all = [
        (Easing::Linear, "linear"),
        (Easing::QuadOut, "quadOut"),
        (Easing::CubicInOut, "cubicInOut"),
        (Easing::ExpOut, "expOut"),
        (Easing::Spring, "spring"),
    ];
    for (e, canon) in all {
        assert_eq!(e.canonical_name(), canon);
        assert_eq!(Easing::from_name(canon), Some(e));
        assert_eq!(Easing::from_str(canon).unwrap(), e);
        assert_eq!(e.eval(-0.5), 0.0);
        assert_eq!(e.eval(0.0), 0.0);
        assert_eq!(e.eval(f64::NAN), 0.0);
        assert_eq!(e.eval(1.0), 1.0);
        assert_eq!(e.eval(2.0), 1.0);
        for &t in &[0.15, 0.4, 0.65, 0.85] {
            let v = e.eval(t);
            assert!(v.is_finite(), "{canon}({t}) must be finite");
        }
    }
    assert_eq!(Easing::from_name("quad_out"), Some(Easing::QuadOut));
    assert_eq!(Easing::from_name("cubic-in-out"), Some(Easing::CubicInOut));
    assert!(Easing::from_str("unknown_curve").is_err());

    let c0 = Color::from_hex("#ff0000").unwrap();
    let c1 = Color::from_hex("#0000ff").unwrap();
    let mid = lerp_color_linear_rgb(c0, c1, 0.5);
    assert!(mid.r > 0.5 && mid.b > 0.5 && mid.g < 0.05);
}

fn build_rich_transition_spec(shift: f64, alpha_scale: f32) -> FigureSpec {
    let mut fig = FigureSpec::subplots(2, 2);

    // Axes 0: 1D + distribution series (Line, Scatter, Bar, FillBetween, ErrorBar, Stem, Histogram, Pie, BoxPlot, ViolinPlot).
    fig.add_line(
        0,
        vec![0.0, 1.0, f64::NAN, 3.0],
        vec![1.0 + shift, 2.0 + shift, f64::NAN, 4.0 + shift],
        Some("L"),
    )
    .unwrap();
    fig.add_scatter(
        0,
        vec![0.5, 1.5, 2.5],
        vec![1.5 + shift, 2.5 + shift, 3.5 + shift],
        Some("S"),
    )
    .unwrap();
    fig.add_bar(
        0,
        vec![0.0, 1.0, 2.0],
        vec![1.0 + shift, 2.0, 1.5],
        0.6,
        Some("B"),
    )
    .unwrap();
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.config.xlim = Some((0.0, 4.0 + shift));
        ax.config.ylim = Some((0.0, 6.0 + shift));
        ax.series.push(SeriesSpec::FillBetween {
            x: vec![0.0, 1.0, 2.0],
            y1: vec![0.2, 0.4 + shift, 0.3],
            y2: vec![1.0, 1.4 + shift, 1.2],
            color: Color::from_hex("#60a5fa").unwrap(),
            alpha: 0.4 * alpha_scale,
            edgecolor: Some(Color::from_hex("#1d4ed8").unwrap()),
            edgewidth: 0.8,
            label: Some("FB".to_string()),
            hatch: HatchPattern::None,
            zorder: 2,
        });
        ax.series.push(SeriesSpec::ErrorBar {
            x: vec![0.5, 1.5],
            y: vec![1.0 + shift, 2.0 + shift],
            xerr: Some(vec![0.1, 0.2]),
            yerr: Some(vec![0.25, 0.35]),
            xerr_low: None,
            yerr_low: None,
            ecolor: None,
            elinewidth: None,
            capthick: None,
            color: Color::BLACK,
            linewidth: 1.0,
            capsize: 3.0,
            marker: MarkerShape::Circle,
            markersize: 4.0,
            alpha: alpha_scale,
            label: Some("EB".to_string()),
            zorder: 3,
        });
        ax.series.push(SeriesSpec::Stem {
            x: vec![0.2, 1.2, 2.2],
            y: vec![0.5 + shift, 1.2 + shift, 0.8 + shift],
            baseline: 0.0,
            line_color: Color::from_hex("#2563eb").unwrap(),
            marker_color: Color::from_hex("#dc2626").unwrap(),
            linewidth: 1.0,
            markersize: 4.0,
            alpha: alpha_scale,
            label: Some("Stem".to_string()),
            zorder: 3,
        });
        ax.series.push(SeriesSpec::Histogram {
            values: vec![0.2 + shift, 0.8, 1.4, 2.0 + shift, 2.5],
            bins: 5,
            range: Some((0.0, 5.0)),
            density: false,
            cumulative: false,
            horizontal: false,
            color: Color::from_hex("#10b981").unwrap(),
            edgecolor: Some(Color::BLACK),
            alpha: 0.7 * alpha_scale,
            label: Some("Hist".to_string()),
            hatch: HatchPattern::None,
            zorder: 1,
        });
        ax.series.push(SeriesSpec::Pie {
            values: vec![10.0 + shift * 5.0, 20.0, 30.0],
            labels: vec!["A".to_string(), "B".to_string(), "C".to_string()],
            colors: vec![
                Color::from_hex("#ef4444").unwrap(),
                Color::from_hex("#3b82f6").unwrap(),
                Color::from_hex("#22c55e").unwrap(),
            ],
            explode: vec![0.0, 0.05 + shift * 0.02, 0.0],
            start_angle_deg: 90.0 + shift * 10.0,
            show_pct: true,
            alpha: alpha_scale,
            zorder: 4,
        });
        ax.series.push(SeriesSpec::BoxPlot {
            positions: vec![1.0],
            groups: vec![BoxGroupData {
                values: vec![
                    0.5 + shift,
                    1.0 + shift,
                    2.0 + shift,
                    3.0 + shift,
                    4.5 + shift,
                ],
                label: Some("G1".to_string()),
            }],
            width: 0.5,
            horizontal: false,
            color: Color::from_hex("#f59e0b").unwrap(),
            edgecolor: Color::BLACK,
            show_fliers: true,
            show_means: true,
            alpha: 0.8 * alpha_scale,
            label: Some("Box".to_string()),
            hatch: HatchPattern::None,
            zorder: 4,
        });
        ax.series.push(SeriesSpec::ViolinPlot {
            positions: vec![2.0],
            groups: vec![ViolinGroupData {
                values: vec![
                    0.2 + shift,
                    0.8 + shift,
                    1.5 + shift,
                    2.2 + shift,
                    2.9 + shift,
                ],
                label: Some("V1".to_string()),
            }],
            width: 0.6,
            horizontal: false,
            color: Color::from_hex("#8b5cf6").unwrap(),
            edgecolor: Color::BLACK,
            show_box: true,
            show_median: true,
            side: Default::default(),
            alpha: 0.7 * alpha_scale,
            label: Some("Violin".to_string()),
            zorder: 4,
        });
    }

    // Axes 1: 2D field series (Image, QuadMesh, Contour, Quiver, HexBin).
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.series.push(SeriesSpec::Image {
            data: vec![0.1 + shift, 0.5, 0.8, 0.3 + shift],
            nrows: 2,
            ncols: 2,
            extent: Some([0.0, 2.0, 0.0, 2.0]),
            colormap: "Viridis".to_string(),
            vmin: Some(0.0),
            vmax: Some(2.0),
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: alpha_scale,
            label: Some("Img".to_string()),
            zorder: 1,
        });
        ax.series.push(SeriesSpec::QuadMesh {
            x_edges: vec![0.0, 1.0, 2.0],
            y_edges: vec![0.0, 1.0, 2.0],
            z: vec![0.2 + shift, 0.6, 0.4, 0.9 + shift],
            nrows: 2,
            ncols: 2,
            colormap: "Plasma".to_string(),
            vmin: Some(0.0),
            vmax: Some(2.0),
            alpha: alpha_scale,
            edgecolor: Some(Color::BLACK),
            linewidth: Some(0.5),
            label: Some("QM".to_string()),
            zorder: 2,
        });
        ax.series.push(SeriesSpec::Contour {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.0, 1.0, 2.0],
            z: vec![0.0, 0.5 + shift, 0.2, 0.4, 1.0 + shift, 0.6, 0.1, 0.7, 0.3],
            nrows: 3,
            ncols: 3,
            levels: vec![0.2, 0.5, 0.8],
            filled: true,
            extend: ColorbarExtend::Neither,
            colormap: "Viridis".to_string(),
            vmin: Some(0.0),
            vmax: Some(2.0),
            linewidth: 0.8,
            linewidths: None,
            linestyles: None,
            alpha: 0.7 * alpha_scale,
            label: Some("CF".to_string()),
            zorder: 2,
        });
        ax.series.push(SeriesSpec::Quiver {
            x: vec![0.5, 1.5],
            y: vec![0.5, 1.5],
            u: vec![0.5 + shift, -0.4],
            v: vec![0.3, 0.6 + shift],
            color: Color::BLACK,
            scale: Some(1.0),
            linewidth: 1.0,
            head_length: 5.0,
            head_width: 3.0,
            alpha: alpha_scale,
            label: Some("Q".to_string()),
            zorder: 3,
        });
        ax.series.push(SeriesSpec::HexBin {
            x: vec![0.2, 0.8, 1.4, 1.8],
            y: vec![0.3 + shift, 0.9, 1.2 + shift, 1.7],
            gridsize: 5,
            colormap: "Inferno".to_string(),
            vmin: Some(0.0),
            vmax: Some(4.0),
            norm: ColorNorm::Linear,
            alpha: alpha_scale,
            label: Some("HB".to_string()),
            zorder: 2,
        });
    }

    // Axes 2: 3D series (Scatter3D, Line3D, Surface3D, Mesh3D).
    {
        let ax = fig.axes_mut(2).unwrap();
        let cam = Camera3D {
            elev_deg: 25.0 + shift * 10.0,
            azim_deg: -60.0 + shift * 30.0,
            ..Camera3D::default()
        };
        ax.projection = AxesProjection::ThreeD(cam);
        ax.series.push(SeriesSpec::Scatter3D {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.5, 1.5, 0.5],
            z: vec![0.2 + shift, 0.9 + shift, 0.4 + shift],
            sizes: vec![16.0, 24.0, 20.0],
            color: Color::from_hex("#2563eb").unwrap(),
            c_values: Some(vec![0.1, 0.5, 0.9]),
            colormap: Some("Viridis".to_string()),
            vmin: Some(0.0),
            vmax: Some(1.0),
            alpha: alpha_scale,
            label: Some("S3".to_string()),
        });
        ax.series.push(SeriesSpec::Line3D {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.0, 1.0, 0.0],
            z: vec![0.0, 0.8 + shift, 0.2],
            color: Color::from_hex("#dc2626").unwrap(),
            linewidth: 1.5,
            alpha: alpha_scale,
            label: Some("L3".to_string()),
            linestyle: plotato_style::LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
        });
        ax.series.push(SeriesSpec::Surface3D {
            x: vec![0.0, 1.0],
            y: vec![0.0, 1.0],
            z: vec![0.0, 0.5 + shift, 0.4, 1.0 + shift],
            nrows: 2,
            ncols: 2,
            colormap: "Viridis".to_string(),
            vmin: Some(0.0),
            vmax: Some(2.0),
            wireframe: false,
            alpha: 0.85 * alpha_scale,
            label: Some("Surf".to_string()),
            vertex_colors: None,
        });
        ax.series.push(SeriesSpec::Mesh3D {
            vertices: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.2 + shift],
                [0.5, 1.0, 0.8 + shift],
            ],
            indices: vec![[0, 1, 2]],
            vertex_colors: Some(vec![
                Color::from_hex("#ef4444").unwrap(),
                Color::from_hex("#22c55e").unwrap(),
                Color::from_hex("#3b82f6").unwrap(),
            ]),
            face_color: Color::from_hex("#94a3b8").unwrap(),
            alpha: alpha_scale,
            label: Some("M3".to_string()),
        });
    }

    // Axes 3: Globe3D with coastline/graticule/geo series.
    {
        let ax = fig.axes_mut(3).unwrap();
        let cam = Camera3D {
            azim_deg: shift * 20.0,
            ..Camera3D::default()
        };
        ax.projection = AxesProjection::Globe3D {
            camera: cam,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::from_hex("#bfdbfe").unwrap(),
            land_color: Color::from_hex("#d1d5db").unwrap(),
            show_borders: true,
            show_rivers: true,
        };
    }
    fig.add_line(
        3,
        vec![-30.0, 0.0, 30.0],
        vec![10.0, 25.0 + shift * 5.0, 15.0],
        Some("Flight"),
    )
    .unwrap();
    fig.add_scatter(3, vec![-10.0, 20.0], vec![35.0, -10.0], Some("Cities"))
        .unwrap();

    fig
}

#[test]
fn transition_interpolates_all_1d_2d_3d_and_distribution_series_and_renders_3d_globe_html() {
    let from = build_rich_transition_spec(0.0, 1.0);
    let mut to = build_rich_transition_spec(1.0, 0.6);
    // Add an extra enter series on `to` so enter-fade path also runs.
    to.add_line(0, vec![0.0, 2.0], vec![0.5, 1.5], Some("Enter"))
        .unwrap();

    let mid = interpolate_specs(&from, &to, 0.5, Easing::CubicInOut);
    assert_eq!(mid.axes.len(), 4);
    if let SeriesSpec::Line { y, .. } = &mid.axes[0].series[0] {
        assert!((y[0] - 1.5).abs() < 1e-6);
        assert!(y[2].is_nan(), "NaN gap must be preserved during tween");
    } else {
        panic!("expected Line at axes[0].series[0]");
    }
    assert_eq!(series_kind_name(&mid.axes[0].series[0]), "line");
    assert_eq!(series_kind_name(&mid.axes[2].series[0]), "scatter3d");

    // Interactive HTML5 for rich 3D + Globe3D figure exercises html/scene3d/{globe,series,mod}.rs!
    let html = render_interactive_html(&from).expect("interactive 3D+Globe HTML should render");
    assert!(html.contains("<!DOCTYPE html>") || html.contains("<!doctype html>"));
    assert!(
        html.contains("<svg") && (html.contains("<path") || html.contains("<rect")),
        "interactive HTML must embed rendered SVG geometry, not an empty <svg/>"
    );
    assert!(
        html.contains("__plotatoInitEmbed") && html.contains("application/json"),
        "interactive HTML must embed controller script and JSON interaction payload"
    );
    // Extract and parse embedded interaction JSON payload to verify 3D & Globe3D scene data.
    let json_start = html
        .find("<script type=\"application/json\"")
        .and_then(|i| html[i..].find('>').map(|j| i + j + 1))
        .expect("missing embedded application/json script tag");
    let json_end = html[json_start..]
        .find("</script>")
        .map(|j| json_start + j)
        .expect("unclosed application/json script tag");
    let payload: Value =
        serde_json::from_str(&html[json_start..json_end]).expect("valid embedded payload JSON");
    let axes_meta = payload["axes"].as_array().expect("payload.axes array");
    assert_eq!(axes_meta.len(), 4);
    assert!(
        !axes_meta[2]["series_3d"].as_array().unwrap().is_empty(),
        "3D panel must serialize non-empty series_3d scene data"
    );
    assert!(
        !axes_meta[3]["series_3d"].as_array().unwrap().is_empty(),
        "Globe3D panel must serialize non-empty series_3d scene data"
    );

    // HtmlBackend + JSON entrypoints.
    let backend = HtmlBackend;
    assert_eq!(backend.kind(), BackendKind::Html);
    assert!(!backend.name().is_empty());
    let out = backend.render(&from, &RenderOptions::default()).unwrap();
    match out {
        RenderOutput::Html(doc) => {
            assert!(doc.contains("__plotatoInitEmbed") && doc.contains("application/json"));
        }
        other => panic!("expected RenderOutput::Html, got {other:?}"),
    }

    let simple_json = FigureSpec::subplots(1, 1).to_json().unwrap();
    let simple_svg = render_svg_json(&simple_json).unwrap();
    assert!(simple_svg.starts_with("<svg") && simple_svg.contains("</svg>"));
    let simple_html = render_interactive_html_json(&simple_json).unwrap();
    assert!(
        simple_html.contains("<svg")
            && simple_html.contains("application/json")
            && simple_html.contains("__plotatoInitEmbed")
    );
    let simple_embed = render_embed_html_json(&simple_json).unwrap();
    assert!(
        simple_embed.contains("plotato-embed")
            && simple_embed.contains("application/json")
            && simple_embed.contains("__plotatoInitEmbed")
    );
    assert!(
        solve_layout_from_json(&simple_json)
            .unwrap()
            .contains("figure_width_pt")
    );

    // Orbit 3D JSON happy path & error paths.
    let three_d_json = from.to_json().unwrap();
    let base_3d_svg = render_svg_json(&three_d_json).unwrap();
    let orbited = orbit_3d_svg_json(&three_d_json, 2, 35.0, 45.0).unwrap();
    assert!(orbited.starts_with("<svg") && orbited.contains("<path"));
    assert_ne!(
        orbited, base_3d_svg,
        "orbiting 3D camera must produce different projected SVG geometry"
    );
    assert!(matches!(
        orbit_3d_svg_json(&three_d_json, 2, f64::NAN, 0.0),
        Err(WasmError::InvalidCameraAngle { .. })
    ));
    assert!(matches!(
        orbit_3d_svg_json(&three_d_json, 0, 20.0, 30.0),
        Err(WasmError::NotThreeD(0))
    ));
    assert!(matches!(
        orbit_3d_svg_json(&three_d_json, 99, 20.0, 30.0),
        Err(WasmError::InvalidAxes(99))
    ));
}

#[test]
fn rfc6901_pointer_and_rfc6902_patch_cover_all_ops_and_error_cases() {
    assert_eq!(parse_json_pointer("").unwrap(), Vec::<String>::new());
    assert_eq!(
        parse_json_pointer("/a~1b/c~0d/0").unwrap(),
        vec!["a/b", "c~d", "0"]
    );
    assert!(matches!(
        parse_json_pointer("no_slash"),
        Err(PatchError::InvalidPointer { .. })
    ));
    assert!(matches!(
        parse_json_pointer("/bad~"),
        Err(PatchError::InvalidPointer { .. })
    ));
    assert!(matches!(
        parse_json_pointer("/bad~2"),
        Err(PatchError::InvalidPointer { .. })
    ));

    let doc: Value = json!({
        "title": "Old",
        "items": [10, 20, 30],
        "meta": {"a/b": 1}
    });
    let ops = vec![
        JsonPatchOp::Test {
            path: "/title".to_string(),
            value: json!("Old"),
        },
        JsonPatchOp::Replace {
            path: "/title".to_string(),
            value: json!("New"),
        },
        JsonPatchOp::Add {
            path: "/items/-".to_string(),
            value: json!(40),
        },
        JsonPatchOp::Add {
            path: "/items/1".to_string(),
            value: json!(15),
        },
        JsonPatchOp::Copy {
            from: "/meta/a~1b".to_string(),
            path: "/copied".to_string(),
        },
        JsonPatchOp::Move {
            from: "/items/0".to_string(),
            path: "/moved".to_string(),
        },
        JsonPatchOp::Remove {
            path: "/meta/a~1b".to_string(),
        },
    ];
    let mut doc = apply_json_patch(&doc, &ops).unwrap();
    assert_eq!(doc["title"], json!("New"));
    assert_eq!(doc["items"], json!([15, 20, 30, 40]));
    assert_eq!(doc["copied"], json!(1));
    assert_eq!(doc["moved"], json!(10));
    assert!(doc["meta"].get("a/b").is_none());

    // Failure cases: TestFailed, out-of-bounds array index, move into self, remove root.
    let err_test = apply_json_patch(
        &doc,
        &[JsonPatchOp::Test {
            path: "/title".to_string(),
            value: json!("Wrong"),
        }],
    )
    .unwrap_err();
    assert!(matches!(err_test, PatchError::TestFailed { .. }));

    let err_oob = apply_json_patch(
        &doc,
        &[JsonPatchOp::Remove {
            path: "/items/99".to_string(),
        }],
    )
    .unwrap_err();
    assert!(matches!(err_oob, PatchError::OperationFailed { .. }));

    let err_root = apply_json_patch(
        &doc,
        &[JsonPatchOp::Remove {
            path: "".to_string(),
        }],
    )
    .unwrap_err();
    assert!(matches!(err_root, PatchError::OperationFailed { .. }));

    let err_move = apply_json_patch(
        &doc,
        &[JsonPatchOp::Move {
            from: "/meta".to_string(),
            path: "/meta/sub".to_string(),
        }],
    )
    .unwrap_err();
    assert!(matches!(err_move, PatchError::OperationFailed { .. }));
    // Replace root + test numeric equality (1 == 1.0).
    doc = apply_json_patch(
        &doc,
        &[JsonPatchOp::Test {
            path: "/copied".to_string(),
            value: json!(1.0),
        }],
    )
    .unwrap();
    assert_eq!(doc["copied"], json!(1));
}

#[test]
fn plotato_engine_hit_test_brush_viewport_and_projections() {
    let mut fig = FigureSpec::subplots(2, 2);
    fig.add_line(
        0,
        vec![0.0, 1.0, 2.0, 3.0],
        vec![0.0, 2.0, 1.0, 3.0],
        Some("Line0"),
    )
    .unwrap();
    fig.add_scatter(0, vec![0.5, 1.5, 2.5], vec![1.0, 2.5, 1.5], Some("Pts0"))
        .unwrap();
    fig.add_bar(
        1,
        vec![0.0, 1.0, 2.0],
        vec![1.0, 3.0, 2.0],
        0.6,
        Some("Bar1"),
    )
    .unwrap();

    // Panel 2: Geo Robinson
    fig.axes_mut(2).unwrap().projection = AxesProjection::geo(GeoProjection::Robinson);
    fig.add_scatter(
        2,
        vec![-10.0, 0.0, 20.0],
        vec![10.0, 20.0, 30.0],
        Some("GeoPts"),
    )
    .unwrap();

    // Panel 3: Polar
    {
        let ax = fig.axes_mut(3).unwrap();
        ax.projection = AxesProjection::Polar;
        ax.config.polar = PolarConfig::default();
    }
    fig.add_line(
        3,
        vec![0.0, 1.5, 3.0, 4.5],
        vec![0.3, 0.8, 0.5, 0.9],
        Some("Pol"),
    )
    .unwrap();

    let mut engine = PlotatoEngine::from_spec(fig).unwrap();
    engine.set_linked_brush(true);
    assert!(engine.linked_brush());

    // Round-trip data_to_screen / screen_to_data and hit-test on axes 0.
    let (sx, sy) = engine.data_to_screen(0, 1.5, 2.5).unwrap();
    let (dx, dy) = engine.screen_to_data(0, sx, sy).unwrap();
    assert!((dx - 1.5).abs() < 1e-3 && (dy - 2.5).abs() < 1e-3);

    let ht = engine
        .hit_test(sx, sy, Some(20.0))
        .expect("should hit axes 0");
    assert_eq!(ht.axes_id, 0);
    assert!(ht.snapped);
    let mark = engine.hit_test_mark(sx, sy, Some(20.0));
    assert!(mark.is_some());

    // Hit-test Geo and Polar axes centers.
    let geo_pb = engine.layout().axes[2].plot_box;
    let geo_ht = engine
        .hit_test(geo_pb.center_x(), geo_pb.center_y(), Some(25.0))
        .expect("should hit geo axes");
    assert_eq!(geo_ht.axes_id, 2);
    assert!(geo_ht.geo.is_some());

    let pol_pb = engine.layout().axes[3].plot_box;
    let pol_ht = engine
        .hit_test(pol_pb.center_x() + 5.0, pol_pb.center_y() - 5.0, Some(25.0))
        .expect("should hit polar axes");
    assert_eq!(pol_ht.axes_id, 3);
    assert!(pol_ht.polar.is_some());

    // Viewport update & validation errors on Cartesian & Geo axes.
    let vp = engine.set_viewport(0, 0.2, 2.8, 0.1, 2.9).unwrap();
    assert_eq!(vp.axes_id, 0);
    assert!(vp.svg.starts_with("<svg"));

    let geo_vp = engine.set_viewport(2, -40.0, 40.0, -20.0, 50.0).unwrap();
    assert_eq!(geo_vp.axes_id, 2);

    assert!(matches!(
        engine.set_viewport(0, f64::NAN, 1.0, 0.0, 1.0),
        Err(WasmError::InvalidViewport(_))
    ));
    assert!(matches!(
        engine.set_viewport(0, 1.0, 1.0, 0.0, 1.0),
        Err(WasmError::InvalidViewport(_))
    ));
    assert!(matches!(
        engine.set_viewport(99, 0.0, 1.0, 0.0, 1.0),
        Err(WasmError::InvalidAxes(99))
    ));
}
