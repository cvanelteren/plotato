use super::*;

#[test]
fn figure_spec_1_0_schema_export_and_roundtrip_validation() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((4.0, 3.0));
    fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.5, 1.5], Some("Signal"))
        .unwrap();
    assert_eq!(fig.spec_version, FIGURE_SPEC_VERSION);
    assert_eq!(fig.spec_version, "1.0");

    let spec_json = fig.to_spec_json().unwrap();
    let parsed_val: serde_json::Value = serde_json::from_str(&spec_json).unwrap();
    assert_eq!(parsed_val["spec_version"], "1.0");
    assert_eq!(parsed_val["schema_version"], FIGURE_SPEC_SCHEMA_VERSION);

    let rt = FigureSpec::from_spec_json(&spec_json).unwrap();
    assert_eq!(rt, fig);

    // Formal JSON Schema 2020-12 export
    let schema = FigureSpec::json_schema();
    assert_eq!(
        schema["$schema"],
        "https://json-schema.org/draft/2020-12/schema"
    );
    assert_eq!(schema["properties"]["spec_version"]["const"], "1.0");
    assert_eq!(schema["properties"]["schema_version"]["const"], 1);
    assert!(schema["$defs"]["AxesSpec"].is_object());
    assert!(schema["$defs"]["Color"].is_object());

    // Round-trip validation helper passes valid spec
    let ok_rep = FigureSpec::validate_json(&spec_json);
    assert!(ok_rep.valid, "errors: {:?}", ok_rep.errors);
    assert_eq!(ok_rep.spec_version.as_deref(), Some("1.0"));
    assert_eq!(ok_rep.schema_version, Some(1));
    assert_eq!(ok_rep.axes_count, 1);
    assert_eq!(ok_rep.series_count, 1);
    assert_eq!(ok_rep.guide_count, 0);

    // Legacy payload without spec_version defaults cleanly to "1.0"
    let mut legacy_val = parsed_val.clone();
    legacy_val.as_object_mut().unwrap().remove("spec_version");
    let legacy_json = serde_json::to_string(&legacy_val).unwrap();
    let legacy_rep = validate_figure_spec_json(&legacy_json);
    assert!(legacy_rep.valid, "errors: {:?}", legacy_rep.errors);
    assert_eq!(legacy_rep.spec_version.as_deref(), Some("1.0"));

    // Invalid spec_version rejected
    for bad in [
        serde_json::json!("2.0"),
        serde_json::json!("0.9"),
        serde_json::json!(""),
        serde_json::json!(1.0),
        serde_json::Value::Null,
    ] {
        let mut bad_val = parsed_val.clone();
        bad_val["spec_version"] = bad;
        let bad_json = serde_json::to_string(&bad_val).unwrap();
        assert!(FigureSpec::from_spec_json(&bad_json).is_err());
        let bad_rep = validate_figure_spec_json(&bad_json);
        assert!(!bad_rep.valid);
        assert!(bad_rep.errors.iter().any(|e| e.path == "/spec_version"));
    }

    // Syntax error and non-object JSON rejected cleanly
    assert!(!validate_figure_spec_json("{not valid json").valid);
    assert!(!validate_figure_spec_json("[1, 2, 3]").valid);

    // Structural data mismatch rejected cleanly
    let mut mismatch = parsed_val.clone();
    mismatch["axes"][0]["series"][0]["Line"]["y"] = serde_json::json!([1.0]);
    let mismatch_rep = validate_figure_spec_json(&serde_json::to_string(&mismatch).unwrap());
    assert!(!mismatch_rep.valid);
    assert!(!mismatch_rep.errors.is_empty());
}

#[test]
fn core_enum_from_name_and_from_str_parsers() {
    // Side
    assert_eq!(Side::from_name("right"), Some(Side::Right));
    assert_eq!(Side::from_name(" R "), Some(Side::Right));
    assert_eq!(Side::from_name("left"), Some(Side::Left));
    assert_eq!(Side::from_name("l"), Some(Side::Left));
    assert_eq!(Side::from_name("top"), Some(Side::Top));
    assert_eq!(Side::from_name("T"), Some(Side::Top));
    assert_eq!(Side::from_name("bottom"), Some(Side::Bottom));
    assert_eq!(Side::from_name("b"), Some(Side::Bottom));
    assert_eq!(Side::from_name("diagonal"), None);
    assert_eq!("left".parse::<Side>().unwrap(), Side::Left);
    assert!("diagonal".parse::<Side>().is_err());

    // LegendLocation
    assert_eq!(
        LegendLocation::from_name("best"),
        Some(LegendLocation::UpperRight)
    );
    assert_eq!(
        LegendLocation::from_name("upper-right"),
        Some(LegendLocation::UpperRight)
    );
    assert_eq!(
        LegendLocation::from_name("UL"),
        Some(LegendLocation::UpperLeft)
    );
    assert_eq!(
        LegendLocation::from_name("lower_left"),
        Some(LegendLocation::LowerLeft)
    );
    assert_eq!(
        LegendLocation::from_name("lower right"),
        Some(LegendLocation::LowerRight)
    );
    assert_eq!(
        LegendLocation::from_name("uc"),
        Some(LegendLocation::UpperCenter)
    );
    assert_eq!(
        LegendLocation::from_name("lc"),
        Some(LegendLocation::LowerCenter)
    );
    assert_eq!(
        LegendLocation::from_name("cl"),
        Some(LegendLocation::CenterLeft)
    );
    assert_eq!(
        LegendLocation::from_name("cr"),
        Some(LegendLocation::CenterRight)
    );
    assert_eq!(LegendLocation::from_name("c"), Some(LegendLocation::Center));
    assert_eq!(
        LegendLocation::from_name("outer-top"),
        Some(LegendLocation::OuterTop)
    );
    assert_eq!(
        LegendLocation::from_name("b"),
        Some(LegendLocation::OuterBottom)
    );
    assert_eq!(
        LegendLocation::from_name("outer left"),
        Some(LegendLocation::OuterLeft)
    );
    assert_eq!(
        LegendLocation::from_name("r"),
        Some(LegendLocation::OuterRight)
    );
    assert_eq!(LegendLocation::from_name("nowhere"), None);
    assert_eq!(
        "outer_top".parse::<LegendLocation>().unwrap(),
        LegendLocation::OuterTop
    );
    assert!("nowhere".parse::<LegendLocation>().is_err());

    // StepMode
    for raw in ["", "none", "FALSE", "default"] {
        assert_eq!(StepMode::from_name(raw), Some(StepMode::None));
    }
    assert_eq!(StepMode::from_name("pre"), Some(StepMode::Pre));
    assert_eq!(StepMode::from_name("steps-pre"), Some(StepMode::Pre));
    assert_eq!(StepMode::from_name("mid"), Some(StepMode::Mid));
    assert_eq!(StepMode::from_name("steps-mid"), Some(StepMode::Mid));
    assert_eq!(StepMode::from_name("post"), Some(StepMode::Post));
    assert_eq!(StepMode::from_name("steps"), Some(StepMode::Post));
    assert_eq!(StepMode::from_name("steps-post"), Some(StepMode::Post));
    assert_eq!(StepMode::from_name("bogus"), None);
    assert_eq!("steps-post".parse::<StepMode>().unwrap(), StepMode::Post);
    assert!("bogus".parse::<StepMode>().is_err());

    // Interpolation
    assert_eq!(
        Interpolation::from_name("nearest"),
        Some(Interpolation::Nearest)
    );
    assert_eq!(
        Interpolation::from_name("NONE"),
        Some(Interpolation::Nearest)
    );
    assert_eq!(
        Interpolation::from_name("bilinear"),
        Some(Interpolation::Bilinear)
    );
    assert_eq!(
        Interpolation::from_name("linear"),
        Some(Interpolation::Bilinear)
    );
    assert_eq!(Interpolation::from_name("bicubic"), None);
    assert_eq!(
        "bilinear".parse::<Interpolation>().unwrap(),
        Interpolation::Bilinear
    );
    assert!("bicubic".parse::<Interpolation>().is_err());

    // ScaleKind (union of PyO3 and FFI aliases)
    assert_eq!(ScaleKind::from_name("linear"), Some(ScaleKind::Linear));
    assert_eq!(
        ScaleKind::from_name("log"),
        Some(ScaleKind::Log { base: 10.0 })
    );
    assert_eq!(
        ScaleKind::from_name("log10"),
        Some(ScaleKind::Log { base: 10.0 })
    );
    assert_eq!(
        ScaleKind::from_name("LOG2"),
        Some(ScaleKind::Log { base: 2.0 })
    );
    assert_eq!(
        ScaleKind::from_name("ln"),
        Some(ScaleKind::Log {
            base: std::f64::consts::E
        })
    );
    assert_eq!(
        ScaleKind::from_name("loge"),
        Some(ScaleKind::Log {
            base: std::f64::consts::E
        })
    );
    assert_eq!(ScaleKind::from_name("date"), Some(ScaleKind::DateTime));
    assert_eq!(ScaleKind::from_name("logit"), Some(ScaleKind::Logit));
    assert_eq!(ScaleKind::from_name("inverse"), Some(ScaleKind::Inverse));
    assert_eq!(ScaleKind::from_name("sin"), Some(ScaleKind::SineLat));
    assert_eq!(
        ScaleKind::from_name("merc"),
        Some(ScaleKind::MercatorLat { thresh: 85.0 })
    );
    assert_eq!(
        ScaleKind::from_name("asinh"),
        Some(ScaleKind::Asinh { linear_width: 1.0 })
    );
    assert_eq!(
        ScaleKind::from_name("biexp"),
        Some(ScaleKind::logicle_default())
    );
    assert_eq!(ScaleKind::from_name("unknown_scale"), None);
    assert_eq!(
        "log2".parse::<ScaleKind>().unwrap(),
        ScaleKind::Log { base: 2.0 }
    );
    assert!("unknown_scale".parse::<ScaleKind>().is_err());
}

#[test]
fn figure_spec_v1_omits_scene3d_key_when_none() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].add_series(SeriesSpec::Line {
        x: vec![0.0, 1.0, 2.0],
        y: vec![1.0, 2.0, 0.5],
        label: Some("sig".into()),
        color: Color::BLACK,
        linewidth: 1.5,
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
        zorder: 0,
        bounds_override: None,
        exclude_from_bounds: false,
    });
    let json1 = fig.to_json().unwrap();
    assert!(
        !json1.contains("\"scene3d\""),
        "scene3d key leaked into default spec"
    );
    let rt = FigureSpec::from_json(&json1).unwrap();
    let json2 = rt.to_json().unwrap();
    assert_eq!(json1, json2, "FigureSpec 1.0 must round-trip byte-for-byte");
}

#[test]
fn layer_serde_roundtrip_with_nan_base64_and_json_null_arrays() {
    use std::sync::Arc;

    // 1. Base64 round-trip preserving NaN in Mesh, Points, Volume, Isosurface, Cube.
    let grid = ScalarGrid3::from_vec(
        vec![0.0, f32::NAN, 1.5, -2.25, 4.0, 5.0, f32::NAN, 7.0],
        [2, 2, 2],
        [0.0, 2.0, 0.0, 2.0, 0.0, 2.0],
    );
    let orig_key = grid.content_key;

    let layers = vec![
        LayerSpec::Mesh(MeshLayer {
            positions: Arc::from([[0.0, 0.0, 0.0], [1.0, f32::NAN, 0.0], [0.0, 1.0, 1.0]]),
            indices: Arc::from([[0, 1, 2]]),
            normals: Some(Arc::from([[0.0, 0.0, 1.0]; 3])),
            color: LayerColor::Mapped {
                values: Arc::from([0.0_f32, f32::NAN, 1.0]),
                map: ScalarMap::default(),
            },
            shading: Shading::Smooth,
            wireframe: Some(WireStyle {
                color: Color::BLACK,
                width_pt: 0.5,
                alpha: 0.8,
            }),
            common: LayerCommon {
                label: Some("mesh".into()),
                alpha: 0.9,
                zorder: 0,
            },
        }),
        LayerSpec::Points(PointsLayer {
            positions: Arc::from([[0.0, 1.0, f32::NAN], [2.0, 3.0, 4.0]]),
            color: LayerColor::PerVertex {
                colors: Arc::from([Color::BLACK, Color::WHITE]),
            },
            radius_pt: 3.5,
            radii_pt: Some(Arc::from([2.0_f32, 4.5])),
            common: LayerCommon {
                label: Some("pts".into()),
                alpha: 1.0,
                zorder: 0,
            },
        }),
        LayerSpec::Volume(VolumeLayer {
            data: grid.clone(),
            map: ScalarMap::default(),
            opacity: vec![[0.0, 0.0], [0.5, 0.3], [1.0, 1.0]],
            mode: VolumeMode::Shaded,
            quality: 2.0,
            common: LayerCommon {
                label: Some("vol".into()),
                alpha: 0.95,
                zorder: 0,
            },
        }),
        LayerSpec::Isosurface(IsosurfaceLayer {
            data: grid,
            levels: vec![0.5, 2.0],
            color: LayerColor::Mapped {
                values: Arc::from(Vec::<f32>::new()),
                map: ScalarMap::default(),
            },
            shading: Shading::Flat,
            common: LayerCommon {
                label: Some("iso".into()),
                alpha: 1.0,
                zorder: 0,
            },
        }),
        LayerSpec::Cube(ImageCubeLayer {
            data: Arc::from(vec![1.0_f32, f32::NAN, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            dims: [1, 2, 2, 2],
            extent: [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            view: SliceView {
                axis: SliceAxis::Z,
                index: 1,
                time: 0,
            },
            map: ScalarMap::default(),
            interpolation: Interpolation::Nearest,
            common: LayerCommon {
                label: Some("cube".into()),
                alpha: 1.0,
                zorder: 2,
            },
        }),
    ];

    for layer in &layers {
        layer.validate().unwrap();
        let json = serde_json::to_string(layer).unwrap();
        let rt: LayerSpec = serde_json::from_str(&json).unwrap();
        rt.validate().unwrap();
        assert_eq!(rt.kind_name(), layer.kind_name());
        assert_eq!(rt.label(), layer.label());
        assert!(rt.legend_entry().is_some());
        if let LayerSpec::Volume(v) = &rt {
            assert_eq!(v.data.content_key, orig_key);
            assert!(v.data.values[1].is_nan());
            assert!(v.data.values[6].is_nan());
            assert_eq!(v.data.values[2], 1.5);
        }
        if let LayerSpec::Mesh(m) = &rt {
            assert!(m.positions[1][1].is_nan());
            if let LayerColor::Mapped { values, .. } = &m.color {
                assert!(values[1].is_nan());
            } else {
                panic!("expected Mapped color");
            }
        }
    }

    // 2. Plain JSON arrays with `null` decode as NaN.
    let json_vol = r#"{
        "kind": "volume",
        "data": {
            "values": [0.0, null, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            "dims": [2, 2, 2],
            "extent": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
        },
        "opacity": [[0.0, 0.0], [1.0, 1.0]]
    }"#;
    let parsed: LayerSpec = serde_json::from_str(json_vol).unwrap();
    parsed.validate().unwrap();
    if let LayerSpec::Volume(v) = parsed {
        assert!(v.data.values[1].is_nan());
        assert_eq!(v.data.values[2], 2.0);
        assert_ne!(v.data.content_key, 0);
    } else {
        panic!("expected Volume");
    }

    let json_mesh = r#"{
        "kind": "mesh",
        "positions": [[0.0, 0.0, 0.0], [1.0, null, 0.0], [0.0, 1.0, 0.0]],
        "indices": [[0, 1, 2]],
        "color": {"mode": "solid", "color": {"r": 1.0, "g": 0.0, "b": 0.0, "a": 1.0}}
    }"#;
    let parsed_mesh: LayerSpec = serde_json::from_str(json_mesh).unwrap();
    parsed_mesh.validate().unwrap();
    if let LayerSpec::Mesh(m) = parsed_mesh {
        assert!(m.positions[1][1].is_nan());
    } else {
        panic!("expected Mesh");
    }
}

#[test]
fn layer_validation_rejects_malformed_inputs_without_panicking() {
    use std::sync::Arc;

    // Out-of-range triangle index
    let bad_idx = LayerSpec::Mesh(MeshLayer {
        positions: Arc::from([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        indices: Arc::from([[0, 1, 2]]),
        normals: None,
        color: LayerColor::Solid {
            color: Color::BLACK,
        },
        shading: Shading::Smooth,
        wireframe: None,
        common: LayerCommon::default(),
    });
    assert!(bad_idx.validate().is_err());

    // Normals length mismatch
    let bad_norm = LayerSpec::Mesh(MeshLayer {
        positions: Arc::from([[0.0, 0.0, 0.0]; 3]),
        indices: Arc::from([[0, 1, 2]]),
        normals: Some(Arc::from([[0.0, 0.0, 1.0]; 2])),
        color: LayerColor::Solid {
            color: Color::BLACK,
        },
        shading: Shading::Smooth,
        wireframe: None,
        common: LayerCommon::default(),
    });
    assert!(matches!(
        bad_norm.validate(),
        Err(CoreError::DataLengthMismatch(_))
    ));

    // Zero dims
    let zero_dim = LayerSpec::Volume(VolumeLayer {
        data: ScalarGrid3::from_vec(vec![], [0, 4, 4], [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        map: ScalarMap::default(),
        opacity: vec![[0.0, 0.0], [1.0, 1.0]],
        mode: VolumeMode::Alpha,
        quality: 2.0,
        common: LayerCommon::default(),
    });
    assert!(zero_dim.validate().is_err());

    // Dimension product overflow
    let overflow_dim = LayerSpec::Volume(VolumeLayer {
        data: ScalarGrid3::from_vec(
            vec![0.0],
            [u32::MAX, u32::MAX, 2],
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        ),
        map: ScalarMap::default(),
        opacity: vec![[0.0, 0.0], [1.0, 1.0]],
        mode: VolumeMode::Alpha,
        quality: 2.0,
        common: LayerCommon::default(),
    });
    assert!(overflow_dim.validate().is_err());

    // Non-monotone opacity
    let bad_opacity = LayerSpec::Volume(VolumeLayer {
        data: ScalarGrid3::from_vec(vec![0.0; 8], [2, 2, 2], [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        map: ScalarMap::default(),
        opacity: vec![[0.0, 0.0], [0.7, 0.5], [0.3, 0.8], [1.0, 1.0]],
        mode: VolumeMode::Alpha,
        quality: 2.0,
        common: LayerCommon::default(),
    });
    assert!(bad_opacity.validate().is_err());

    // RasterPolicy::Never rejected on axes with a volume layer
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].config.scene3d = Some(Scene3DOptions {
        rasterize: RasterPolicy::Never,
        ..Scene3DOptions::default()
    });
    fig.axes[0]
        .series
        .push(SeriesSpec::Layer(Box::new(LayerSpec::Volume(
            VolumeLayer {
                data: ScalarGrid3::from_vec(
                    vec![0.0; 8],
                    [2, 2, 2],
                    [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                ),
                map: ScalarMap::default(),
                opacity: vec![[0.0, 0.0], [1.0, 1.0]],
                mode: VolumeMode::Alpha,
                quality: 2.0,
                common: LayerCommon::default(),
            },
        ))));
    assert!(fig.validate().is_err());

    // Invalid base64 returns serde error, does not panic
    let bad_b64 = r#"{"kind":"points","positions":"!!!not-b64","color":{"mode":"solid","color":{"r":0.0,"g":0.0,"b":0.0,"a":1.0}}}"#;
    assert!(serde_json::from_str::<LayerSpec>(bad_b64).is_err());

    // Truncated binary buffer returns typed CoreError
    assert!(
        LayerSpec::from_meta_and_buffers(
            r#"{"kind":"volume","dims":[2,2,2],"extent":[0,1,0,1,0,1]}"#,
            &[("values", &[1, 2, 3])]
        )
        .is_err()
    );
}

#[test]
fn cloning_figure_with_256_cubed_volume_shares_arc_zero_copy() {
    use std::sync::Arc;

    let n = 256usize * 256 * 256;
    let raw: Arc<[f32]> = Arc::from(vec![0.25_f32; n]);
    let grid = ScalarGrid3::new(
        Arc::clone(&raw),
        [256, 256, 256],
        [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    );
    let orig_key = grid.content_key;

    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0]
        .series
        .push(SeriesSpec::Layer(Box::new(LayerSpec::Volume(
            VolumeLayer {
                data: grid,
                map: ScalarMap::default(),
                opacity: vec![[0.0, 0.0], [1.0, 1.0]],
                mode: VolumeMode::Alpha,
                quality: 2.0,
                common: LayerCommon::default(),
            },
        ))));

    let cloned = fig.clone();
    match (&fig.axes[0].series[0], &cloned.axes[0].series[0]) {
        (SeriesSpec::Layer(l1), SeriesSpec::Layer(l2)) => match (l1.as_ref(), l2.as_ref()) {
            (LayerSpec::Volume(v1), LayerSpec::Volume(v2)) => {
                assert!(Arc::ptr_eq(&v1.data.values, &v2.data.values));
                assert!(Arc::ptr_eq(&v1.data.values, &raw));
                assert_eq!(v1.data.content_key, orig_key);
                assert_eq!(v2.data.content_key, orig_key);
            }
            _ => panic!("expected Volume layers"),
        },
        _ => panic!("expected Layer series"),
    }
}
