use super::derived::{
    CONTROL_VARIANTS, LAYER_VARIANTS, PAINT_CMD_VARIANTS, SCALE_VARIANTS, SERIES_VARIANTS,
    control_variant_name, derived_geo_projection_names, layer_variant_name, paint_cmd_variant_name,
    scale_variant_name, series_variant_name,
};
use super::*;
use plotato_core::{
    ControlSpec, DisplayList, DisplayRect, DropdownOption, LayerSpec as CoreLayerSpec, PaintCmd,
    ScaleKind,
};
use plotato_grammar::{GrammarSpec, Table, compile_grammar};
use plotato_style::{Colormap, MarkerShape, Theme};

#[test]
fn all_schema_topics_succeed_and_stay_synced() {
    for topic in SCHEMA_TOPICS {
        let val = query_schema(Some(topic), None, 25)
            .unwrap_or_else(|e| panic!("topic {topic} failed: {e}"));
        assert_eq!(val["topic"], *topic);
    }

    let spec_doc = query_schema(Some("spec"), None, 25).unwrap();
    assert_eq!(spec_doc["schema_version"], FIGURE_SPEC_SCHEMA_VERSION);
    let example_str = serde_json::to_string(&spec_doc["minimal_example"]).unwrap();
    let parsed = FigureSpec::from_json(&example_str).expect("minimal_example must parse");
    parsed.validate().expect("minimal_example must validate");

    // Ensure optional non-default keys are advertised in topic="spec"
    let top_keys = spec_doc["top_level_keys"].as_array().unwrap();
    assert!(top_keys.iter().any(|v| v == "text_mode"));
    assert!(top_keys.iter().any(|v| v == "typst_preamble"));
    let cfg_keys = spec_doc["axes_config_keys"].as_array().unwrap();
    assert!(cfg_keys.iter().any(|v| v == "xlabel_rotation"));
    assert!(cfg_keys.iter().any(|v| v == "tick_color_x"));

    let cmaps = query_schema(Some("colormaps"), None, 10).unwrap();
    assert_eq!(cmaps["total"], Colormap::builtin_names().len());
    assert_eq!(cmaps["returned"], 10);

    let search = query_schema(None, Some("viridis"), 20).unwrap();
    let cm_hits = search["matches"]["colormaps"].as_array().unwrap();
    assert!(cm_hits.iter().any(|v| {
        v.as_str()
            .is_some_and(|s| s.eq_ignore_ascii_case("viridis"))
    }));

    // Overall limit cap applies across all buckets combined
    let lim1 = query_schema(None, Some("a"), 1).unwrap();
    let total_hits: usize = lim1["matches"]
        .as_object()
        .unwrap()
        .values()
        .map(|v| v.as_array().unwrap().len())
        .sum();
    assert_eq!(total_hits, 1);

    assert!(query_schema(Some("nonexistent_topic"), None, 20).is_err());
}

#[test]
fn all_27_advertised_series_variants_deserialize_and_validate() {
    let doc = query_schema(Some("series"), None, 50).unwrap();
    let variants = doc["variants"].as_array().unwrap();
    assert_eq!(variants.len(), 27);
    assert_eq!(variants.len(), SERIES_VARIANTS.len());

    let color = json!({"r": 0.1, "g": 0.4, "b": 0.8, "a": 1.0});
    let mut seen_names = std::collections::BTreeSet::new();
    for variant in variants {
        let name = variant["name"].as_str().unwrap();
        let keys: Vec<&str> = variant["key_fields"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();

        let mut fields = serde_json::Map::new();
        for &k in &keys {
            let val = match (name, k) {
                ("DisplayList", "display_list") => json!({"commands": []}),
                ("DisplayList", "legend_color") => Value::Null,
                ("Layer", "kind") => json!("mesh"),
                ("Layer", "positions") => {
                    json!([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
                }
                ("Layer", "indices") => json!([[0, 1, 2]]),
                ("Layer", "normals" | "wireframe") => Value::Null,
                ("Layer", "color") => json!({"mode": "solid", "color": color}),
                ("Layer", "shading") => json!("smooth"),
                ("Layer", "common") => json!({"label": "LayerMesh", "alpha": 1.0, "zorder": 0}),
                ("Surface3D", "x") => json!([0.0, 1.0, 0.0, 1.0]),
                ("Surface3D", "y") => json!([0.0, 0.0, 1.0, 1.0]),
                ("TriColor" | "TriContour", "x") => json!([0.0, 1.0, 0.0]),
                ("TriColor" | "TriContour", "y") => json!([0.0, 0.0, 1.0]),
                ("TriColor" | "TriContour", "z") => json!([1.0, 2.0, 3.0]),
                ("Quiver" | "Barbs", "u" | "v") => json!([1.0, 2.0]),
                ("GeoRaster", "values") => json!([]),
                ("GeoMesh", "lons") => json!([0.0, 1.0, 0.5]),
                ("GeoMesh", "lats") => json!([0.0, 0.0, 1.0]),
                ("GeoMesh", "cell_offsets") => json!([0, 3]),
                ("GeoMesh", "values") => json!([1.0]),
                ("Histogram", "density") => json!(false),
                ("StreamPlot", "density") => json!(1.0),
                (_, "x" | "y" | "y1" | "y2" | "positions" | "heights" | "sizes") => {
                    json!([0.0, 1.0])
                }
                ("Line3D" | "Scatter3D", "z") => json!([0.0, 1.0]),
                (_, "z" | "data" | "u" | "v") => json!([1.0, 2.0, 3.0, 4.0]),
                (_, "values") => json!([1.0, 2.0]),
                (_, "x_edges" | "y_edges") => json!([0.0, 1.0, 2.0]),
                (_, "groups") => json!([{"label": "G1", "values": [1.0, 2.0, 3.0]}]),
                (_, "nrows" | "ncols") => json!(2),
                (_, "bins" | "gridsize") => json!(4),
                (
                    _,
                    "width" | "linewidth" | "edgewidth" | "markersize" | "capsize" | "head_length"
                    | "head_width" | "arrow_size" | "length_pt",
                ) => json!(1.0),
                (_, "baseline" | "start_angle_deg") => json!(0.0),
                (_, "alpha") => json!(1.0),
                (_, "zorder") => json!(1),
                (
                    _,
                    "horizontal"
                    | "cumulative"
                    | "show_fliers"
                    | "show_means"
                    | "show_box"
                    | "show_median"
                    | "origin_lower"
                    | "filled"
                    | "wireframe"
                    | "show_pct"
                    | "exclude_from_bounds",
                ) => json!(false),
                (_, "color" | "edgecolor" | "line_color" | "marker_color" | "face_color") => {
                    color.clone()
                }
                (_, "colors") => json!([color, color]),
                (_, "labels") => json!(["A", "B"]),
                (_, "explode") => json!([0.0, 0.0]),
                (_, "linestyle") => json!("Solid"),
                (_, "marker") => json!("None"),
                (_, "step") => json!("None"),
                (_, "hatch") => json!("None"),
                (_, "side") => json!("both"),
                (_, "interpolation") => json!("Nearest"),
                (_, "extend") => json!("Neither"),
                (_, "norm") => json!("Linear"),
                (_, "colormap") => json!("Viridis"),
                (_, "x_bounds" | "y_bounds") => json!([0.0, 1.0]),
                (_, "extent") => json!([0.0, 1.0, 0.0, 1.0]),
                (_, "levels") => json!([1.5, 2.5]),
                (_, "rgba") => json!([
                    255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255
                ]),
                (_, "vertices") => {
                    json!([[0.0, 0.0, 1.0], [1.0, 0.0, 2.0], [0.0, 1.0, 3.0]])
                }
                (_, "indices" | "triangles") => json!([[0, 1, 2]]),
                (_, "label") => json!("Series"),
                (
                    _,
                    "bottoms" | "c_values" | "vmin" | "vmax" | "range" | "category_labels" | "xerr"
                    | "yerr" | "xerr_low" | "yerr_low" | "ecolor" | "elinewidth" | "capthick"
                    | "scale" | "dash_pattern" | "dash_offset" | "capstyle" | "markerfacecolor"
                    | "markeredgecolor" | "markeredgewidth" | "bounds_override" | "source_crs"
                    | "affine" | "linewidths" | "linestyles" | "vertex_colors" | "linewidth_range"
                    | "linewidth_field" | "density_y" | "increments" | "flip_barb",
                ) => Value::Null,
                other => panic!("Unhandled field {other:?} in SeriesSpec test"),
            };
            fields.insert(k.to_string(), val);
        }

        let wrapped = json!({ name: Value::Object(fields) });
        let parsed: SeriesSpec = serde_json::from_value(wrapped)
            .unwrap_or_else(|e| panic!("SeriesSpec::{name} failed deserialization: {e}"));
        assert_eq!(series_variant_name(&parsed), name);
        assert!(seen_names.insert(name.to_string()));

        let mut fig = sample_minimal_spec();
        fig.axes[0].series = vec![parsed];
        fig.validate()
            .unwrap_or_else(|e| panic!("SeriesSpec::{name} failed FigureSpec::validate: {e}"));
    }
    assert_eq!(seen_names.len(), SERIES_VARIANTS.len());

    let marker_shapes = doc["marker_shapes"].as_array().unwrap();
    assert_eq!(marker_shapes.len(), 25);
    for ms in marker_shapes {
        let parsed: MarkerShape = serde_json::from_value(ms["json"].clone())
            .unwrap_or_else(|e| panic!("MarkerShape {:?} failed deserialization: {e}", ms["json"]));
        assert_eq!(
            parsed.is_stroke_only(),
            ms["stroke_only"].as_bool().unwrap()
        );
        for alias in ms["aliases"].as_array().unwrap() {
            let a = alias.as_str().unwrap();
            assert_eq!(
                MarkerShape::from_str_spec(a),
                Some(parsed),
                "alias {a:?} did not resolve to {parsed:?}"
            );
        }
    }
    assert!(marker_shapes.iter().any(|m| m["json"] == "HLine"));
    assert!(marker_shapes.iter().any(|m| m["json"] == "VLine"));
}

#[test]
fn overview_matches_registered_tools_and_all_examples_parse_and_validate() {
    let overview = query_schema(Some("overview"), None, 50).unwrap();
    let overview_str = serde_json::to_string(&overview).unwrap();
    assert!(
        !overview_str.contains("4 pure-Rust"),
        "overview must not contain stale '4 pure-Rust' text"
    );

    let registered_names: Vec<String> = crate::tools::tool_definitions()
        .into_iter()
        .map(|t| t["name"].as_str().unwrap().to_string())
        .collect();
    let overview_names: Vec<String> = overview["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(overview_names, registered_names);
    assert_eq!(overview["tool_count"].as_u64().unwrap(), 10);
    assert_eq!(registered_names.len(), 10);
    let compact_names: Vec<String> = crate::tools::tool_definitions_compact()
        .into_iter()
        .map(|t| t["name"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        compact_names,
        vec!["plotato_schema", "plotato_exec", "plotato_inspect"]
    );

    let check_spec_val = |label: &str, val: &Value| {
        let s =
            serde_json::to_string(val).unwrap_or_else(|e| panic!("{label}: serialize failed: {e}"));
        let parsed = FigureSpec::from_json(&s)
            .unwrap_or_else(|e| panic!("{label}: FigureSpec::from_json failed: {e}"));
        parsed
            .validate()
            .unwrap_or_else(|e| panic!("{label}: FigureSpec::validate failed: {e}"));
    };

    // Validate all embedded FigureSpec examples across geo, grammar, palettes, streaming, wasm
    let geo = query_schema(Some("geo"), None, 50).unwrap();
    for (name, spec_val) in geo["examples"].as_object().unwrap() {
        check_spec_val(&format!("geo.examples.{name}"), spec_val);
    }

    let grammar = query_schema(Some("grammar"), None, 50).unwrap();
    check_spec_val(
        "grammar.compiled_figure_spec_example",
        &grammar["compiled_figure_spec_example"],
    );
    let tool_args = &grammar["tool_call_example"]["arguments"];
    let g_spec: GrammarSpec = serde_json::from_value(tool_args["grammar"].clone())
        .expect("grammar tool_call_example.arguments.grammar must parse");
    let g_table = Table::from_json_value(&tool_args["data"])
        .expect("grammar tool_call_example.arguments.data must parse");
    let compiled =
        compile_grammar(&g_table, &g_spec).expect("grammar example must compile to FigureSpec");
    compiled.validate().expect("compiled grammar must validate");

    let palettes = query_schema(Some("palettes"), None, 50).unwrap();
    assert_eq!(palettes["counts"]["sanzo_wada"].as_u64().unwrap(), 15);
    assert_eq!(palettes["counts"]["editorial"].as_u64().unwrap(), 6);
    assert_eq!(
        palettes["counts"]["hypsometric_sea_level"]
            .as_u64()
            .unwrap(),
        4
    );
    check_spec_val(
        "palettes.example_figure_spec",
        &palettes["example_figure_spec"],
    );

    let streaming = query_schema(Some("streaming"), None, 50).unwrap();
    check_spec_val(
        "streaming.example_figure_spec",
        &streaming["example_figure_spec"],
    );

    let wasm = query_schema(Some("wasm"), None, 50).unwrap();
    check_spec_val("wasm.example_figure_spec", &wasm["example_figure_spec"]);
}

/// Extract Rust enum variant identifiers from a `pub enum <Name> { ... }` block in source code.
/// Used to verify `#[non_exhaustive]` enums in `plotato-core` so adding a new variant fails tests.
fn extract_enum_variants_from_source(source: &str, enum_name: &str) -> Vec<String> {
    let needle = format!("pub enum {enum_name}");
    let start = source
        .find(&needle)
        .unwrap_or_else(|| panic!("Could not locate `{needle}` in plotato-core source"));
    let body_start = source[start..]
        .find('{')
        .map(|i| start + i + 1)
        .expect("enum opening brace");
    let mut depth = 1usize;
    let mut body_end = body_start;
    for (idx, ch) in source[body_start..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    body_end = body_start + idx;
                    break;
                }
            }
            _ => {}
        }
    }
    let body = &source[body_start..body_end];
    let mut variants = Vec::new();
    let mut brace_depth = 0usize;
    let mut paren_depth = 0usize;
    for line in body.lines() {
        let trimmed = line.trim();
        let at_top = brace_depth == 0 && paren_depth == 0;
        if at_top
            && !trimmed.is_empty()
            && !trimmed.starts_with("//")
            && !trimmed.starts_with('#')
            && trimmed
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_uppercase())
        {
            let ident: String = trimmed
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !ident.is_empty() {
                variants.push(ident);
            }
        }
        for ch in trimmed.chars() {
            match ch {
                '{' => brace_depth += 1,
                '}' => brace_depth = brace_depth.saturating_sub(1),
                '(' => paren_depth += 1,
                ')' => paren_depth = paren_depth.saturating_sub(1),
                _ => {}
            }
        }
    }
    variants
}

#[test]
fn schema_exhaustively_covers_series_layers_controls_paint_cmds_scales_and_langs() {
    // 1. Themes resolve via Theme::by_name
    for &name in BUILTIN_THEME_NAMES {
        assert!(
            Theme::by_name(name).is_some(),
            "BUILTIN_THEME_NAMES contains unknown theme {name:?}"
        );
    }

    // 2. Geo projections match GeoProjection::builtin_names() exactly
    let geo_doc = query_schema(Some("geo"), None, 50).unwrap();
    assert_eq!(
        geo_doc["projections"].as_array().unwrap().len(),
        derived_geo_projection_names().len()
    );

    // 3. LayerSpec exhaustiveness (both runtime deserialization + source variant check)
    let layer_src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../plotato-core/src/spec/layer.rs"),
    )
    .expect("read plotato-core layer.rs");
    let src_layer_variants = extract_enum_variants_from_source(&layer_src, "LayerSpec");
    assert_eq!(
        src_layer_variants.len(),
        LAYER_VARIANTS.len(),
        "New LayerSpec variant detected in plotato-core ({src_layer_variants:?}); update crates/plotato-mcp/src/schema/derived.rs!"
    );
    let solid_color = json!({"mode": "solid", "color": {"r": 0.1, "g": 0.4, "b": 0.8, "a": 1.0}});
    let unit_extent = json!([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
    let layer_samples: Vec<(&str, Value)> = vec![
        (
            "mesh",
            json!({
                "kind": "mesh",
                "positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]],
                "indices": [[0, 1, 2]],
                "color": solid_color
            }),
        ),
        (
            "points",
            json!({
                "kind": "points",
                "positions": [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
                "color": solid_color
            }),
        ),
        (
            "volume",
            json!({
                "kind": "volume",
                "data": {
                    "dims": [2, 2, 2],
                    "values": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
                    "extent": unit_extent
                }
            }),
        ),
        (
            "isosurface",
            json!({
                "kind": "isosurface",
                "data": {
                    "dims": [2, 2, 2],
                    "values": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
                    "extent": unit_extent
                },
                "levels": [0.35],
                "color": solid_color
            }),
        ),
        (
            "cube",
            json!({
                "kind": "cube",
                "data": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                "dims": [1, 2, 2, 2],
                "extent": unit_extent
            }),
        ),
    ];
    for (kind, sample) in layer_samples {
        let parsed: CoreLayerSpec = serde_json::from_value(sample)
            .unwrap_or_else(|e| panic!("LayerSpec::{kind} failed to deserialize: {e}"));
        assert_eq!(layer_variant_name(&parsed), kind);
        assert_eq!(parsed.kind_name(), kind);
        parsed
            .validate()
            .unwrap_or_else(|e| panic!("LayerSpec::{kind} failed validation: {e}"));
    }

    // 4. ControlSpec exhaustiveness (runtime round-trip + source variant check)
    let ctrl_src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../plotato-core/src/spec/interactive.rs"),
    )
    .expect("read plotato-core interactive.rs");
    let src_ctrl_variants = extract_enum_variants_from_source(&ctrl_src, "ControlSpec");
    assert_eq!(
        src_ctrl_variants.len(),
        CONTROL_VARIANTS.len(),
        "New ControlSpec variant detected in plotato-core ({src_ctrl_variants:?}); update crates/plotato-mcp/src/schema/derived.rs!"
    );
    let ctrl_samples: Vec<ControlSpec> = vec![
        ControlSpec::Slider {
            id: "s1".to_string(),
            label: "Slider".to_string(),
            min: 0.0,
            max: 1.0,
            step: 0.1,
            value: 0.5,
            unit: None,
            format: None,
            play: None,
            bindings: vec![],
            throttle_ms: 33,
            host_callback: false,
        },
        ControlSpec::Toggle {
            id: "t1".to_string(),
            label: "Toggle".to_string(),
            value: true,
            bindings: vec![],
            host_callback: false,
        },
        ControlSpec::Dropdown {
            id: "d1".to_string(),
            label: "Drop".to_string(),
            options: vec![DropdownOption {
                value: "a".to_string(),
                label: "A".to_string(),
            }],
            selected: "a".to_string(),
            bindings: vec![],
            host_callback: false,
        },
        ControlSpec::Custom {
            id: "c1".to_string(),
            label: "Custom".to_string(),
            plugin_kind: "demo".to_string(),
            value: json!(1),
            config: json!({}),
            bindings: vec![],
            host_callback: false,
        },
    ];
    for ctrl in &ctrl_samples {
        let kind = control_variant_name(ctrl);
        assert!(CONTROL_VARIANTS.iter().any(|v| v.name == kind));
        let encoded = serde_json::to_value(ctrl).unwrap();
        assert_eq!(encoded["kind"], kind);
        let decoded: ControlSpec = serde_json::from_value(encoded).unwrap();
        assert_eq!(&decoded, ctrl);
    }

    // 5. PaintCmd exhaustiveness + DisplayList validation
    let cmds = vec![
        PaintCmd::Polyline {
            points: vec![[0.0, 0.0], [1.0, 1.0]],
            stroke: Default::default(),
            closed: false,
            space: Default::default(),
        },
        PaintCmd::Polygon {
            exterior: vec![[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
            holes: vec![],
            fill: None,
            stroke: None,
            space: Default::default(),
        },
        PaintCmd::Circle {
            cx: 0.5,
            cy: 0.5,
            radius: 0.2,
            fill: None,
            stroke: None,
            space: Default::default(),
        },
        PaintCmd::Arc {
            cx: 0.5,
            cy: 0.5,
            radius: 0.2,
            start_deg: 0.0,
            end_deg: 90.0,
            stroke: Default::default(),
            space: Default::default(),
        },
        PaintCmd::Wedge {
            cx: 0.5,
            cy: 0.5,
            radius: 0.2,
            inner_radius: 0.0,
            start_deg: 0.0,
            end_deg: 90.0,
            fill: None,
            stroke: None,
            space: Default::default(),
        },
        PaintCmd::Rect {
            rect: DisplayRect::new(0.0, 0.0, 1.0, 1.0),
            fill: None,
            stroke: None,
            space: Default::default(),
        },
        PaintCmd::Text {
            x: 0.5,
            y: 0.5,
            text: "hi".to_string(),
            style: Default::default(),
            space: Default::default(),
        },
        PaintCmd::Path {
            segments: vec![
                plotato_core::PathSeg::MoveTo([0.0, 0.0]),
                plotato_core::PathSeg::LineTo([1.0, 1.0]),
            ],
            fill: None,
            fill_rule: Default::default(),
            stroke: Some(Default::default()),
            space: Default::default(),
        },
        PaintCmd::Raster {
            rect: DisplayRect::new(0.0, 0.0, 1.0, 1.0),
            width: 1,
            height: 1,
            rgba: vec![255, 0, 0, 255],
            alpha: 1.0,
            interpolation: plotato_core::Interpolation::Nearest,
            rotation_deg: 0.0,
            space: Default::default(),
        },
        PaintCmd::PushClip {
            rect: DisplayRect::new(0.0, 0.0, 1.0, 1.0),
            space: Default::default(),
        },
        PaintCmd::PopClip,
        PaintCmd::Group {
            id: Some("g1".to_string()),
            zorder: None,
            clip_on: true,
            opacity: 1.0,
            rotation_deg: 0.0,
            pivot: None,
            commands: vec![],
        },
    ];
    assert_eq!(cmds.len(), PAINT_CMD_VARIANTS.len());
    for (cmd, desc) in cmds.iter().zip(PAINT_CMD_VARIANTS.iter()) {
        assert_eq!(paint_cmd_variant_name(cmd), desc.name);
    }
    let dl = DisplayList {
        commands: cmds,
        ..DisplayList::default()
    };
    dl.validate()
        .expect("DisplayList with all 12 PaintCmd variants must validate");

    // 6. ScaleKind exhaustiveness
    let scales_doc = query_schema(Some("scales"), None, 50).unwrap();
    let scale_variants = scales_doc["variants"].as_array().unwrap();
    assert_eq!(scale_variants.len(), SCALE_VARIANTS.len());
    for entry in scale_variants {
        let parsed: ScaleKind = serde_json::from_value(entry["json"].clone()).unwrap();
        assert_eq!(scale_variant_name(&parsed), entry["name"].as_str().unwrap());
    }

    // 7. All 6 schema languages produce compact idioms
    for &lang in SUPPORTED_SCHEMA_LANGS {
        let doc = query_schema_with_lang(Some("overview"), None, 10, Some(lang)).unwrap();
        assert_eq!(doc["lang"], lang);
        assert!(doc["idioms"].is_object());
    }
    assert!(query_schema_with_lang(Some("overview"), None, 10, Some("cobol")).is_err());
}
