use super::*;
use plotato_grammar::{GrammarSpec, Table, compile_grammar};
use plotato_style::{Colormap, MarkerShape};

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
fn all_26_advertised_series_variants_deserialize_and_validate() {
    let doc = query_schema(Some("series"), None, 50).unwrap();
    let variants = doc["variants"].as_array().unwrap();
    assert_eq!(variants.len(), 26);

    let color = json!({"r": 0.1, "g": 0.4, "b": 0.8, "a": 1.0});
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
                    | "affine" | "linestyles" | "vertex_colors" | "linewidth_range"
                    | "linewidth_field" | "increments" | "flip_barb",
                ) => Value::Null,
                other => panic!("Unhandled field {other:?} in SeriesSpec test"),
            };
            fields.insert(k.to_string(), val);
        }

        let wrapped = json!({ name: Value::Object(fields) });
        let parsed: SeriesSpec = serde_json::from_value(wrapped)
            .unwrap_or_else(|e| panic!("SeriesSpec::{name} failed deserialization: {e}"));

        let mut fig = sample_minimal_spec();
        fig.axes[0].series = vec![parsed];
        fig.validate()
            .unwrap_or_else(|e| panic!("SeriesSpec::{name} failed FigureSpec::validate: {e}"));
    }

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
    assert_eq!(overview["tool_count"].as_u64().unwrap(), 9);
    assert_eq!(registered_names.len(), 9);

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
