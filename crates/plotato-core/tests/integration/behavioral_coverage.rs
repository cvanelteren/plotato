use plotato_core::cartogram::{
    CartogramConfig, CartogramKind, apply_cartogram, apply_country_cartogram,
    apply_geojson_cartogram,
};
use plotato_core::patch::{apply_json_patch, parse_json_pointer};
use plotato_core::reactive::{
    ParamValue, ReactiveRuntime, UpdateTier, eval_easing, series_alpha, set_series_alpha,
};
use plotato_core::{
    AxesProjection, Camera3D, ColorNorm, ColorbarExtend, CoreError, FigureSpec, GeoProjection,
    InteractiveSpec, Interpolation, KeyframeEasing, SeriesSpec, StepMode,
};
use plotato_geo::NaturalEarthResolution;
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape};
use serde_json::json;

#[test]
fn spec_validation_catches_length_overflow_and_bounds_errors_across_all_series_types() {
    let assert_invalid = |series: SeriesSpec, expected_substr: &str| {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes_mut(0).unwrap().series.push(series);
        let err = fig.validate().expect_err(&format!(
            "expected validation error containing {expected_substr:?}"
        ));
        assert!(
            err.to_string().contains(expected_substr),
            "expected {expected_substr:?} in {err}"
        );
    };

    // Line mismatch
    assert_invalid(
        SeriesSpec::Line {
            x: vec![0.0, 1.0],
            y: vec![0.0],
            color: Color::BLACK,
            linewidth: 1.0,
            linestyle: LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::None,
            markersize: 0.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            step: StepMode::None,
            label: None,
            zorder: 0,
            bounds_override: None,
            exclude_from_bounds: false,
        },
        "Line",
    );

    // Scatter: x/y mismatch, sizes mismatch, c_values mismatch, source_len < len, source_indices len & OOB
    let make_scatter =
        |x: Vec<f64>,
         y: Vec<f64>,
         sizes: Vec<f64>,
         c_values: Option<Vec<f64>>,
         source_len: Option<usize>,
         source_indices: Option<Vec<usize>>| SeriesSpec::Scatter {
            x,
            y,
            sizes,
            color: Color::BLACK,
            c_values,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            alpha: 1.0,
            edgecolor: None,
            edgewidth: 0.0,
            label: None,
            zorder: 0,
            source_len,
            source_indices,
        };
    assert_invalid(
        make_scatter(vec![1.0, 2.0], vec![1.0], vec![], None, None, None),
        "Scatter",
    );
    assert_invalid(
        make_scatter(
            vec![1.0, 2.0, 3.0],
            vec![1.0, 2.0, 3.0],
            vec![10.0, 20.0],
            None,
            None,
            None,
        ),
        "sizes.len",
    );
    assert_invalid(
        make_scatter(
            vec![1.0, 2.0],
            vec![1.0, 2.0],
            vec![],
            Some(vec![1.0]),
            None,
            None,
        ),
        "c_values.len",
    );
    assert_invalid(
        make_scatter(vec![1.0, 2.0], vec![1.0, 2.0], vec![], None, Some(1), None),
        "source_len",
    );
    assert_invalid(
        make_scatter(
            vec![1.0, 2.0],
            vec![1.0, 2.0],
            vec![],
            None,
            Some(5),
            Some(vec![0]),
        ),
        "source_indices.len",
    );
    assert_invalid(
        make_scatter(
            vec![1.0, 2.0],
            vec![1.0, 2.0],
            vec![],
            None,
            Some(2),
            Some(vec![0, 5]),
        ),
        "source_indices",
    );

    // Bar mismatch + bottoms mismatch
    assert_invalid(
        SeriesSpec::Bar {
            positions: vec![0.0, 1.0],
            heights: vec![1.0],
            bottoms: None,
            width: 0.5,
            horizontal: false,
            color: Color::BLACK,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            hatch: HatchPattern::None,
            category_labels: None,
            zorder: 0,
        },
        "Bar",
    );
    assert_invalid(
        SeriesSpec::Bar {
            positions: vec![0.0, 1.0],
            heights: vec![1.0, 2.0],
            bottoms: Some(vec![0.0]),
            width: 0.5,
            horizontal: false,
            color: Color::BLACK,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            hatch: HatchPattern::None,
            category_labels: None,
            zorder: 0,
        },
        "bottoms.len",
    );

    // FillBetween & ErrorBar mismatches
    assert_invalid(
        SeriesSpec::FillBetween {
            x: vec![0.0, 1.0],
            y1: vec![0.0],
            y2: vec![1.0, 2.0],
            color: Color::BLACK,
            alpha: 1.0,
            edgecolor: None,
            edgewidth: 0.0,
            label: None,
            hatch: HatchPattern::None,
            zorder: 0,
        },
        "FillBetween",
    );
    for (xerr, yerr, xerr_low, yerr_low) in [
        (Some(vec![0.1]), None, None, None),
        (None, Some(vec![0.1]), None, None),
        (None, None, Some(vec![0.1]), None),
        (None, None, None, Some(vec![0.1])),
    ] {
        assert_invalid(
            SeriesSpec::ErrorBar {
                x: vec![0.0, 1.0],
                y: vec![0.0, 1.0],
                xerr,
                yerr,
                xerr_low,
                yerr_low,
                ecolor: None,
                elinewidth: None,
                capthick: None,
                color: Color::BLACK,
                linewidth: 1.0,
                capsize: 2.0,
                marker: MarkerShape::None,
                markersize: 0.0,
                alpha: 1.0,
                label: None,
                zorder: 0,
            },
            "ErrorBar",
        );
    }

    // Image, GeoRaster, QuadMesh, GeoMesh, Contour, Quiver, Surface3D, Scatter3D, Line3D, Mesh3D, HexBin, Stem, Pie, StreamPlot, Barbs
    assert_invalid(
        SeriesSpec::Image {
            data: vec![1.0],
            nrows: 2,
            ncols: 2,
            extent: None,
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        },
        "Image",
    );
    assert_invalid(
        SeriesSpec::GeoRaster {
            values: vec![1.0],
            rgba: None,
            nrows: 2,
            ncols: 2,
            x_bounds: (0.0, 1.0),
            y_bounds: (0.0, 1.0),
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
            source_crs: None,
            affine: None,
        },
        "GeoRaster",
    );
    assert_invalid(
        SeriesSpec::QuadMesh {
            x_edges: vec![0.0, 1.0],
            y_edges: vec![0.0, 1.0],
            z: vec![1.0, 2.0],
            nrows: 2,
            ncols: 2,
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            alpha: 1.0,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: 0,
        },
        "QuadMesh",
    );
    assert_invalid(
        SeriesSpec::GeoMesh {
            lons: vec![0.0, 1.0],
            lats: vec![0.0],
            cell_offsets: vec![0, 2],
            values: vec![1.0],
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            alpha: 1.0,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: 0,
        },
        "GeoMesh",
    );
    assert_invalid(
        SeriesSpec::Contour {
            x: vec![0.0, 1.0],
            y: vec![0.0, 1.0],
            z: vec![1.0],
            nrows: 2,
            ncols: 2,
            levels: vec![0.5],
            filled: false,
            extend: ColorbarExtend::Neither,
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            linewidth: 1.0,
            linewidths: None,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder: 0,
        },
        "Grid series",
    );
    assert_invalid(
        SeriesSpec::Quiver {
            x: vec![0.0, 1.0],
            y: vec![0.0, 1.0],
            u: vec![1.0],
            v: vec![1.0, 2.0],
            color: Color::BLACK,
            scale: None,
            linewidth: 1.0,
            head_length: 4.0,
            head_width: 3.0,
            alpha: 1.0,
            label: None,
            zorder: 0,
        },
        "Quiver",
    );
    assert_invalid(
        SeriesSpec::Surface3D {
            x: vec![0.0, 1.0],
            y: vec![0.0, 1.0],
            z: vec![1.0],
            nrows: 2,
            ncols: 2,
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            wireframe: false,
            alpha: 1.0,
            label: None,
            vertex_colors: None,
        },
        "Surface3D",
    );
    assert_invalid(
        SeriesSpec::Scatter3D {
            x: vec![0.0, 1.0],
            y: vec![0.0],
            z: vec![0.0, 1.0],
            sizes: vec![10.0],
            color: Color::BLACK,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            alpha: 1.0,
            label: None,
        },
        "Scatter3D",
    );
    assert_invalid(
        SeriesSpec::Line3D {
            x: vec![0.0, 1.0],
            y: vec![0.0],
            z: vec![0.0, 1.0],
            color: Color::BLACK,
            linewidth: 1.0,
            alpha: 1.0,
            label: None,
            linestyle: plotato_style::LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
        },
        "Line3D",
    );
    assert_invalid(
        SeriesSpec::Mesh3D {
            vertices: vec![[0.0, 0.0, 0.0]],
            indices: vec![[0, 1, 2]],
            vertex_colors: None,
            face_color: Color::BLACK,
            alpha: 1.0,
            label: None,
        },
        "Mesh3D",
    );
    assert_invalid(
        SeriesSpec::HexBin {
            x: vec![0.0, 1.0],
            y: vec![0.0],
            gridsize: 5,
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            norm: ColorNorm::Linear,
            alpha: 1.0,
            label: None,
            zorder: 0,
        },
        "HexBin",
    );
    assert_invalid(
        SeriesSpec::Stem {
            x: vec![0.0, 1.0],
            y: vec![0.0],
            baseline: 0.0,
            line_color: Color::BLACK,
            marker_color: Color::BLACK,
            linewidth: 1.0,
            markersize: 4.0,
            alpha: 1.0,
            label: None,
            zorder: 0,
        },
        "Stem",
    );
    assert_invalid(
        SeriesSpec::TriContour {
            x: vec![0.0, 1.0],
            y: vec![0.0],
            z: vec![0.0, 1.0],
            triangles: None,
            levels: vec![0.5],
            filled: false,
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            linewidth: 1.0,
            alpha: 1.0,
            label: None,
            zorder: 0,
        },
        "Tri series",
    );
    assert_invalid(
        SeriesSpec::StreamPlot {
            x: vec![0.0, 1.0],
            y: vec![0.0, 1.0],
            u: vec![1.0],
            v: vec![1.0, 2.0, 3.0, 4.0],
            nrows: 2,
            ncols: 2,
            density: 1.0,
            color: None,
            colormap: None,
            linewidth: 1.0,
            arrow_size: 1.0,
            alpha: 1.0,
            label: None,
            zorder: 0,
            vmin: None,
            vmax: None,
            linewidth_range: None,
            density_y: None,
            linewidth_field: None,
        },
        "StreamPlot",
    );
    assert_invalid(
        SeriesSpec::Barbs {
            x: vec![0.0, 1.0],
            y: vec![0.0],
            u: vec![5.0, 10.0],
            v: vec![5.0, 10.0],
            color: Color::BLACK,
            length_pt: 6.0,
            linewidth: 1.0,
            alpha: 1.0,
            label: None,
            zorder: 0,
            increments: None,
            flip_barb: None,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
        },
        "Barbs",
    );
}

#[test]
fn reactive_runtime_validation_eval_and_core_json_patch_work_end_to_end() {
    // ParamValue conversions & easing & UpdateTier.
    assert_eq!(ParamValue::Bool(true).as_f64(), Some(1.0));
    assert_eq!(ParamValue::Text("3.5".to_string()).as_f64(), Some(3.5));
    assert_eq!(ParamValue::Number(0.0).as_bool(), Some(false));
    assert_eq!(ParamValue::Text("yes".to_string()).as_bool(), Some(true));
    assert_eq!(ParamValue::Text("off".to_string()).as_bool(), Some(false));
    assert_eq!(ParamValue::Text("maybe".to_string()).as_bool(), None);
    assert_eq!(ParamValue::Number(4.0).to_key_string(), "4");
    assert_eq!(ParamValue::Number(4.25).to_key_string(), "4.25");
    assert_eq!(ParamValue::Bool(false).to_json_value(), json!(false));
    assert_eq!(
        UpdateTier::UniformViewOnly.combine(UpdateTier::VisibilityOnly),
        UpdateTier::VisibilityOnly
    );
    for e in [
        KeyframeEasing::Linear,
        KeyframeEasing::QuadOut,
        KeyframeEasing::CubicInOut,
        KeyframeEasing::ExpOut,
        KeyframeEasing::Spring,
    ] {
        let v = eval_easing(0.5, e);
        assert!(v.is_finite());
    }

    // Series alpha getter/setter across line & scatter.
    let mut fig = FigureSpec::subplots(1, 2);
    fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 3.0], Some("L"))
        .unwrap();
    fig.add_scatter(1, vec![0.0, 1.0], vec![2.0, 1.0], Some("S"))
        .unwrap();
    assert!((series_alpha(&fig.axes[0].series[0]) - 1.0).abs() < 1e-6);
    set_series_alpha(&mut fig.axes[0].series[0], 0.35);
    assert!((series_alpha(&fig.axes[0].series[0]) - 0.35).abs() < 1e-6);

    // Valid InteractiveSpec with slider, toggle, dropdown, axis_link, and brush.
    let inter_json = r#"{
        "controls": [
            {
                "kind": "slider",
                "id": "gain",
                "label": "Gain",
                "min": 0.0,
                "max": 10.0,
                "step": 0.5,
                "value": 2.0,
                "bindings": [
                    {
                        "kind": "json_patch_template",
                        "layout_invariant": true,
                        "ops": [
                            {
                                "op": "replace",
                                "path": "/axes/0/series/0/Line/linewidth",
                                "value": {"source": "affine", "scale": 0.5, "offset": 1.0}
                            }
                        ]
                    }
                ]
            },
            {
                "kind": "toggle",
                "id": "show_line",
                "label": "Show",
                "value": true,
                "bindings": [
                    {"kind": "series_visibility", "axes_id": 0, "series_indices": [0]}
                ]
            },
            {
                "kind": "dropdown",
                "id": "mode",
                "label": "Mode",
                "options": [{"value": "a", "label": "Alpha"}, {"value": "b", "label": "Beta"}],
                "selected": "a",
                "bindings": [
                    {
                        "kind": "json_patch_template",
                        "layout_invariant": false,
                        "ops": [
                            {
                                "op": "replace",
                                "path": "/axes/0/config/title",
                                "value": {"source": "format_string", "template": "Mode: {value}"}
                            }
                        ]
                    }
                ]
            }
        ],
        "axis_links": [
            {"id": "sync_x", "axes_ids": [0, 1], "link_x": true, "link_y": false}
        ],
        "brushes": [
            {"id": "b0", "axes_ids": [0, 1], "linked": true}
        ]
    }"#;
    let inter = InteractiveSpec::from_json(inter_json)
        .expect("valid InteractiveSpec JSON must deserialize");
    fig.interactive = Some(inter);
    fig.validate()
        .expect("FigureSpec with valid InteractiveSpec must validate");

    let mut rt = ReactiveRuntime::new(fig.clone()).expect("ReactiveRuntime::new must succeed");
    let eff_toggle = rt.set_param("show_line", ParamValue::Bool(false)).unwrap();
    assert_eq!(eff_toggle.tier, UpdateTier::VisibilityOnly);
    assert!(
        eff_toggle.touched_axes.contains(&0)
            && series_alpha(&eff_toggle.spec.axes[0].series[0]).abs() < 1e-6,
        "toggling show_line=false must zero alpha of axes 0 series 0"
    );

    let eff_mode = rt
        .set_param("mode", ParamValue::Text("b".to_string()))
        .unwrap();
    assert_eq!(
        eff_mode.spec.axes[0].config.title.as_deref(),
        Some("Mode: b")
    );

    let eff_gain = rt.set_param("gain", ParamValue::Number(4.0)).unwrap();
    if let SeriesSpec::Line { linewidth, .. } = &eff_gain.spec.axes[0].series[0] {
        assert!((*linewidth - 3.0).abs() < 1e-6);
    } else {
        panic!("expected Line series on axes 0");
    }

    // Invalid interactive specs caught by reactive/validate.rs:
    // bad camera_link referencing non-3D axes, duplicate link axes, bad brush alpha.
    let mut bad_fig = FigureSpec::subplots(1, 2);
    bad_fig.axes_mut(0).unwrap().projection = AxesProjection::Cartesian2D;
    bad_fig.axes_mut(1).unwrap().projection = AxesProjection::ThreeD(Camera3D::default());
    let bad_cam_link: InteractiveSpec = serde_json::from_value(json!({
        "camera_links": [{"id": "c1", "axes_ids": [0, 1]}]
    }))
    .unwrap();
    bad_fig.interactive = Some(bad_cam_link);
    assert!(matches!(bad_fig.validate(), Err(CoreError::InvalidSpec(_))));

    let bad_brush: InteractiveSpec = serde_json::from_value(json!({
        "brushes": [{"id": "b1", "axes_ids": [0], "unselected_alpha": 1.5}]
    }))
    .unwrap();
    bad_fig.interactive = Some(bad_brush);
    assert!(matches!(bad_fig.validate(), Err(CoreError::InvalidSpec(_))));

    // Core RFC 6901 / 6902 patch coverage.
    assert_eq!(parse_json_pointer("/a~1b/0").unwrap(), vec!["a/b", "0"]);
    let mut v = json!({"x": [1, 2], "name": "a"});
    let ops = json!([
        {"op": "replace", "path": "/name", "value": "b"},
        {"op": "add", "path": "/x/-", "value": 3},
        {"op": "copy", "from": "/name", "path": "/name2"},
        {"op": "move", "from": "/x/0", "path": "/first"},
        {"op": "test", "path": "/first", "value": 1},
        {"op": "remove", "path": "/name2"}
    ]);
    apply_json_patch(&mut v, &ops).unwrap();
    assert_eq!(v["name"], json!("b"));
    assert_eq!(v["first"], json!(1));
    assert_eq!(v["x"], json!([2, 3]));
    assert!(
        fig.apply_patch(r#"[{"op":"replace","path":"/suptitle","value":"CorePatched"}]"#)
            .is_ok()
    );
    assert_eq!(fig.suptitle.as_deref(), Some("CorePatched"));
}

#[test]
fn cartogram_dorling_and_contiguous_emit_polygons_circles_and_geojson_regions() {
    assert_eq!(
        CartogramKind::from_name("dorling").unwrap(),
        CartogramKind::Dorling
    );
    assert_eq!(
        CartogramKind::from_name("gastner-newman").unwrap(),
        CartogramKind::Contiguous
    );
    assert!(CartogramKind::from_name("bogus").is_err());

    let geojson = r#"{
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "North", "pop": 80.0},
                "geometry": {"type": "Polygon", "coordinates": [[[-20.0, 10.0], [20.0, 10.0], [20.0, 40.0], [-20.0, 40.0], [-20.0, 10.0]]]}
            },
            {
                "type": "Feature",
                "properties": {"name": "South", "pop": 20.0},
                "geometry": {"type": "Polygon", "coordinates": [[[-20.0, -30.0], [20.0, -30.0], [20.0, 5.0], [-20.0, 5.0], [-20.0, -30.0]]]}
            }
        ]
    }"#;

    let mut fig = FigureSpec::subplots(1, 2);
    let theme = fig.effective_theme();

    // Dorling via GeoJSON with background + labels.
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::geo(GeoProjection::PlateCarree);
        let cfg = CartogramConfig {
            kind: CartogramKind::Dorling,
            show_background: true,
            show_labels: true,
            max_iter: 80,
            ..CartogramConfig::default()
        };
        let res =
            apply_geojson_cartogram(ax, geojson, "pop", None, Some("name"), &cfg, &theme).unwrap();
        assert_eq!(res.kind, CartogramKind::Dorling);
        assert_eq!(res.circles.len(), 2);
    }

    // Contiguous Gastner-Newman diffusion via GeoJSON.
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.projection = AxesProjection::geo(GeoProjection::PlateCarree);
        let cfg = CartogramConfig {
            kind: CartogramKind::Contiguous,
            grid_size: 24,
            diffusion_passes: 1,
            ..CartogramConfig::default()
        };
        let res =
            apply_geojson_cartogram(ax, geojson, "pop", None, Some("name"), &cfg, &theme).unwrap();
        assert_eq!(res.kind, CartogramKind::Contiguous);
        assert!(!ax.patches.is_empty());
    }

    // Country cartogram via Natural Earth built-in polygons.
    let mut fig_c = FigureSpec::subplots(1, 1);
    let ax_c = fig_c.axes_mut(0).unwrap();
    ax_c.projection = AxesProjection::geo(GeoProjection::Robinson);
    let vals = [
        ("United States", 330.0),
        ("France", 68.0),
        ("Germany", 84.0),
        ("Japan", 125.0),
    ];
    let c_res = apply_country_cartogram(
        ax_c,
        &vals,
        None,
        &CartogramConfig::default(),
        &theme,
        NaturalEarthResolution::Res110m,
        None,
    )
    .unwrap();
    assert!(c_res.circles.len() >= 3);

    // Direct apply_cartogram returns empty result for empty regions and Err on length mismatch.
    let empty_ok = apply_cartogram(
        ax_c,
        &[],
        &[],
        None,
        None,
        &CartogramConfig::default(),
        &theme,
    )
    .unwrap();
    assert!(empty_ok.circles.is_empty());
    let mismatch_err = apply_cartogram(
        ax_c,
        &[],
        &[10.0],
        None,
        None,
        &CartogramConfig::default(),
        &theme,
    );
    assert!(mismatch_err.is_err());
}
