use super::*;

#[test]
fn qa_spec_svg_and_journal_preset_tools_over_stdio_jsonrpc() {
    let bin = env!("CARGO_BIN_EXE_plotato-mcp");
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn plotato-mcp");

    let mut child_in = child.stdin.take().unwrap();
    let mut child_out = BufReader::new(child.stdout.take().unwrap());

    let mut send_recv = |req: Value| -> Value {
        writeln!(child_in, "{}", serde_json::to_string(&req).unwrap()).unwrap();
        child_in.flush().unwrap();
        let mut line = String::new();
        let n = child_out.read_line(&mut line).unwrap();
        assert!(n > 0, "unexpected EOF from plotato-mcp");
        serde_json::from_str(line.trim()).unwrap()
    };

    // 1. Initialize
    let init = send_recv(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2025-06-18"}
    }));
    assert_eq!(init["result"]["protocolVersion"], "2025-06-18");

    // 2. list_journal_presets (all + filtered)
    let presets_resp = send_recv(json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "list_journal_presets",
            "arguments": {}
        }
    }));
    assert_eq!(presets_resp["result"]["isError"], false);
    let presets_doc = parse_text_block(&presets_resp["result"]);
    let preset_names: Vec<&str> = presets_doc["presets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["name"].as_str().unwrap())
        .collect();
    for expected in [
        "nature",
        "science",
        "pnas",
        "a4",
        "single_col",
        "double_col",
    ] {
        assert!(preset_names.contains(&expected), "missing {expected}");
    }

    let single_preset_resp = send_recv(json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "list_journal_presets",
            "arguments": {"name": "a4"}
        }
    }));
    assert_eq!(single_preset_resp["result"]["isError"], false);
    let a4_doc = parse_text_block(&single_preset_resp["result"]);
    assert_eq!(a4_doc["preset"]["name"], "a4");
    assert_eq!(a4_doc["preset"]["col2_mm"], 210.0);
    assert_eq!(a4_doc["preset"]["max_height_mm"], 297.0);

    // 3. validate_figure_spec (valid + include_schema, and invalid spec_version)
    let valid_spec = minimal_spec_json();
    let val_ok = send_recv(json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "validate_figure_spec",
            "arguments": {"spec": valid_spec, "include_schema": true}
        }
    }));
    assert_eq!(val_ok["result"]["isError"], false);
    let val_doc = parse_text_block(&val_ok["result"]);
    assert_eq!(val_doc["valid"], true);
    assert_eq!(val_doc["spec_version"], "1.0");
    assert_eq!(val_doc["schema_version"], FIGURE_SPEC_SCHEMA_VERSION);
    assert_eq!(
        val_doc["json_schema"]["properties"]["spec_version"]["const"],
        "1.0"
    );

    let mut bad_spec = minimal_spec_json();
    bad_spec["spec_version"] = json!("9.9");
    let val_bad = send_recv(json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {
            "name": "validate_figure_spec",
            "arguments": {"spec": bad_spec}
        }
    }));
    assert_eq!(val_bad["result"]["isError"], false);
    let bad_doc = parse_text_block(&val_bad["result"]);
    assert_eq!(bad_doc["valid"], false);
    assert!(!bad_doc["errors"].as_array().unwrap().is_empty());

    // 4. render_figure_svg caches figure_id and produces valid SVG
    let svg_resp = send_recv(json!({
        "jsonrpc": "2.0",
        "id": 6,
        "method": "tools/call",
        "params": {
            "name": "render_figure_svg",
            "arguments": {"spec": minimal_spec_json()}
        }
    }));
    assert_eq!(svg_resp["result"]["isError"], false);
    let svg_doc = parse_text_block(&svg_resp["result"]);
    assert_eq!(svg_doc["format"], "svg");
    assert_eq!(svg_doc["spec_version"], "1.0");
    assert!(svg_doc["text"].as_str().unwrap().starts_with("<svg "));
    let cached_fid = svg_doc["figure_id"].as_str().unwrap().to_string();

    // 5. check_figure_qa on cached figure_id with strict=true + journal mismatch
    let qa_strict = send_recv(json!({
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {
            "name": "check_figure_qa",
            "arguments": {
                "figure_id": &cached_fid,
                "journal": "single_col",
                "strict": true
            }
        }
    }));
    assert_eq!(qa_strict["result"]["isError"], false);
    let qa_doc = parse_text_block(&qa_strict["result"]);
    assert_eq!(qa_doc["figure_id"], cached_fid);
    assert_eq!(qa_doc["strict"], true);
    assert_eq!(qa_doc["ok"], false);
    assert!(
        qa_doc["issues"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["code"] == "journal_width_mismatch")
    );
    assert!(qa_doc["summary_text"].as_str().unwrap().contains("FAIL"));

    // 6. check_figure_qa with custom_journal matching the 4.0in (101.6mm) figure passes strict=true
    let qa_custom = send_recv(json!({
        "jsonrpc": "2.0",
        "id": 8,
        "method": "tools/call",
        "params": {
            "name": "check_figure_qa",
            "arguments": {
                "figure_id": &cached_fid,
                "custom_journal": {
                    "name": "custom_102",
                    "col1_mm": 101.6,
                    "col2_mm": 180.0,
                    "max_height_mm": 200.0,
                    "min_font_pt": 6.0
                },
                "strict": true
            }
        }
    }));
    assert_eq!(qa_custom["result"]["isError"], false);
    let custom_doc = parse_text_block(&qa_custom["result"]);
    assert_eq!(custom_doc["ok"], true, "issues: {:?}", custom_doc["issues"]);
    assert_eq!(custom_doc["score"], 100);
    assert_eq!(custom_doc["journal"], "custom_102");

    drop(child_in);
    let status = child.wait().unwrap();
    assert!(status.success());
}

#[test]
fn render_grammar_tool_compiles_renders_checks_qa_caches_and_rejects_invalid_inputs() {
    let out_dir = make_temp_dir("grammar");
    let mut server = McpServer::new(ServerConfig {
        allow_output_dir: Some(out_dir.clone()),
        ..ServerConfig::default()
    });

    let grammar = json!({
        "aes": {"x": "x", "y": "y", "color": "group"},
        "layers": [
            {"geom": "point", "size": 24.0, "alpha": 0.9},
            {"geom": "smooth", "method": {"kind": "ols"}, "se": true}
        ],
        "facet": {"kind": "wrap", "by": "cohort", "ncol": 2, "scales": "fixed"},
        "labels": {
            "title": "Grammar MCP Test",
            "xlabel": "Time ($t$)",
            "ylabel": "Signal ($y$)"
        },
        "theme": {
            "name": "ultraplot",
            "size_in": [5.5, 2.8],
            "dpi": 120.0,
            "abc": "(a)"
        }
    });
    let data = json!({
        "x": [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
        "y": [1.1, 2.0, 3.2, 4.1, 1.9, 3.0, 4.4, 5.5, 0.8, 1.5, 2.3, 3.1, 1.6, 2.7, 3.8, 5.1],
        "group": [
            "Ctrl", "Ctrl", "Ctrl", "Ctrl",
            "Drug", "Drug", "Drug", "Drug",
            "Ctrl", "Ctrl", "Ctrl", "Ctrl",
            "Drug", "Drug", "Drug", "Drug"
        ],
        "cohort": [
            "A", "A", "A", "A", "A", "A", "A", "A",
            "B", "B", "B", "B", "B", "B", "B", "B"
        ]
    });

    // 1. Render SVG with QA check enabled
    let svg_res = call_tool_ok(
        &mut server,
        1,
        "plotato_render_grammar",
        json!({
            "grammar": grammar,
            "data": data,
            "format": "svg",
            "check": true
        }),
    );
    let svg_doc = parse_text_block(&svg_res);
    assert_eq!(svg_doc["ok"], true);
    assert_eq!(svg_doc["format"], "svg");
    assert_eq!(svg_doc["table_rows"], 16);
    assert_eq!(svg_doc["table_cols"], 4);
    assert_eq!(svg_doc["layer_count"], 2);
    assert_eq!(svg_doc["axes_count"], 2);
    assert_eq!(svg_doc["grid"]["nrows"], 1);
    assert_eq!(svg_doc["grid"]["ncols"], 2);
    assert!(svg_doc["text"].as_str().unwrap().starts_with("<svg "));
    assert!(
        svg_doc["text"]
            .as_str()
            .unwrap()
            .contains("Grammar MCP Test")
    );
    assert!(svg_doc["qa"].is_object());
    assert!(svg_doc["qa"]["score"].as_u64().is_some());
    assert!(svg_doc["qa"]["summary_text"].as_str().is_some());
    let fid = svg_doc["figure_id"].as_str().unwrap().to_string();

    // Cached figure_id can be inspected and re-rendered via plotato_render
    let insp_doc = parse_text_block(&call_tool_ok(
        &mut server,
        2,
        "plotato_inspect",
        json!({"figure_id": &fid}),
    ));
    assert_eq!(insp_doc["figure_id"], fid);
    assert_eq!(insp_doc["layout"]["axes_count"], 2);

    // 2. Render PNG + PDF + sandboxed file output using JSON string arguments
    let png_out = out_dir.join("grammar_chart.png");
    let png_res = call_tool_ok(
        &mut server,
        3,
        "plotato_render_grammar",
        json!({
            "grammar": serde_json::to_string(&grammar).unwrap(),
            "data": serde_json::to_string(&data).unwrap(),
            "format": "png",
            "output_path": png_out.to_string_lossy()
        }),
    );
    let png_meta = parse_text_block(&png_res);
    assert_eq!(png_meta["format"], "png");
    assert_eq!(png_meta["dpi"], 120.0);
    assert_eq!(png_res["content"][1]["type"], "image");
    assert_eq!(png_res["content"][1]["mimeType"], "image/png");
    assert!(png_out.exists());

    // 3. Inline grammar.data + PDF rendering + journal QA check
    let mut inline_grammar = grammar.clone();
    inline_grammar["data"] = data.clone();
    let pdf_res = call_tool_ok(
        &mut server,
        4,
        "plotato_render_grammar",
        json!({
            "grammar": inline_grammar,
            "format": "pdf",
            "journal": "single_col",
            "strict": true
        }),
    );
    let pdf_doc = parse_text_block(&pdf_res);
    assert_eq!(pdf_doc["format"], "pdf");
    let pdf_bytes = BASE64_STD
        .decode(pdf_doc["data_base64"].as_str().unwrap())
        .unwrap();
    assert!(pdf_bytes.starts_with(b"%PDF-"));
    assert_eq!(pdf_doc["qa"]["journal"], "single_col");
    assert_eq!(pdf_doc["qa"]["strict"], true);

    // 4. Invalid-input error paths
    let err_missing_grammar = call_tool_err(&mut server, 10, "plotato_render_grammar", json!({}));
    assert_eq!(err_missing_grammar["error_type"], "ValidationError");

    let err_missing_data = call_tool_err(
        &mut server,
        11,
        "plotato_render_grammar",
        json!({"grammar": grammar}),
    );
    assert_eq!(err_missing_data["error_type"], "ValidationError");
    assert!(err_missing_data["error"].as_str().unwrap().contains("data"));

    let err_col_len = call_tool_err(
        &mut server,
        12,
        "plotato_render_grammar",
        json!({
            "grammar": grammar,
            "data": {"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0]}
        }),
    );
    assert_eq!(err_col_len["error_type"], "ValidationError");

    let err_no_layers = call_tool_err(
        &mut server,
        13,
        "plotato_render_grammar",
        json!({
            "grammar": {"aes": {"x": "x", "y": "y"}, "layers": []},
            "data": {"x": [1.0, 2.0], "y": [3.0, 4.0]}
        }),
    );
    assert_eq!(err_no_layers["error_type"], "ValidationError");

    let err_unknown_key = call_tool_err(
        &mut server,
        14,
        "plotato_render_grammar",
        json!({"grammar": grammar, "data": data, "bogus": 1}),
    );
    assert!(
        err_unknown_key["error"]
            .as_str()
            .unwrap()
            .contains("Unexpected")
    );

    let err_bad_dpi = call_tool_err(
        &mut server,
        15,
        "plotato_render_grammar",
        json!({"grammar": grammar, "data": data, "dpi": 5000.0}),
    );
    assert_eq!(err_bad_dpi["error_type"], "ValidationError");

    let err_bad_check = call_tool_err(
        &mut server,
        16,
        "plotato_render_grammar",
        json!({"grammar": grammar, "data": data, "check": "yes"}),
    );
    assert_eq!(err_bad_check["error_type"], "ValidationError");

    let err_outside_sandbox = call_tool_err(
        &mut server,
        17,
        "plotato_render_grammar",
        json!({
            "grammar": grammar,
            "data": data,
            "format": "svg",
            "output_path": "../escape.svg"
        }),
    );
    assert_eq!(err_outside_sandbox["error_type"], "PermissionError");

    let _ = fs::remove_dir_all(&out_dir);
}

#[test]
fn schema_wave1_wave2_topics_search_and_render_examples() {
    let mut server = McpServer::new(ServerConfig::default());

    for (idx, topic) in ["geo", "grammar", "palettes", "streaming", "wasm"]
        .iter()
        .enumerate()
    {
        let doc = parse_text_block(&call_tool_ok(
            &mut server,
            idx as u64 + 1,
            "plotato_schema",
            json!({"topic": topic}),
        ));
        assert_eq!(doc["topic"], *topic);
    }

    // Verify geo examples render cleanly via plotato_render to SVG
    let geo_doc = parse_text_block(&call_tool_ok(
        &mut server,
        20,
        "plotato_schema",
        json!({"topic": "geo"}),
    ));
    for (idx, (name, ex_spec)) in geo_doc["examples"].as_object().unwrap().iter().enumerate() {
        let svg_doc = parse_text_block(&call_tool_ok(
            &mut server,
            30 + idx as u64,
            "plotato_render",
            json!({"spec": ex_spec, "format": "svg"}),
        ));
        assert!(
            svg_doc["text"].as_str().unwrap().starts_with("<svg "),
            "geo example {name} did not render valid SVG"
        );
    }

    // Verify grammar topic tool_call_example executes directly against plotato_render_grammar
    let grammar_doc = parse_text_block(&call_tool_ok(
        &mut server,
        40,
        "plotato_schema",
        json!({"topic": "grammar"}),
    ));
    let call_args = grammar_doc["tool_call_example"]["arguments"].clone();
    let rendered = parse_text_block(&call_tool_ok(
        &mut server,
        41,
        "plotato_render_grammar",
        call_args,
    ));
    assert_eq!(rendered["ok"], true);
    assert_eq!(rendered["format"], "svg");
    assert!(rendered["text"].as_str().unwrap().starts_with("<svg "));
    assert!(rendered["qa"].is_object());

    // Verify keyword search discovers Wave 1 & Wave 2 features
    for (idx, (needle, expected_topic)) in [
        ("healpix", "geo"),
        ("topo_hypsometric", "palettes"),
        ("facetgrid", "grammar"),
        ("ringbuffer", "streaming"),
        ("marimo", "wasm"),
    ]
    .iter()
    .enumerate()
    {
        let search_doc = parse_text_block(&call_tool_ok(
            &mut server,
            50 + idx as u64,
            "plotato_schema",
            json!({"query": needle, "limit": 20}),
        ));
        let topics = search_doc["matches"]["topics"].as_array().unwrap();
        assert!(
            topics.iter().any(|t| t["topic"] == *expected_topic),
            "search({needle:?}) should include topic {expected_topic:?}, got {topics:?}"
        );
    }
}
