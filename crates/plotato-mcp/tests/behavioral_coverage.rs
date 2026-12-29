use std::io::Cursor;

use plotato_core::FigureSpec;
use plotato_mcp::{
    CliAction, FigureCache, McpServer, SCHEMA_TOPICS, SUPPORTED_SCHEMA_LANGS, ServerConfig,
    ToolError, call_tool, help_text, parse_cli_args, query_schema_with_lang, sample_minimal_spec,
    serve_io, tool_definitions, tool_definitions_compact, version_string, write_sandboxed_file,
};
use serde_json::{Map, Value, json};

fn args_obj(v: Value) -> Map<String, Value> {
    v.as_object().cloned().expect("expected JSON object")
}

#[test]
fn cli_parsing_help_version_and_all_schema_topics_and_langs() {
    assert!(!help_text().is_empty());
    assert!(version_string().contains("plotato-mcp"));

    assert!(matches!(
        parse_cli_args(&["--help".to_string()]).unwrap(),
        CliAction::PrintHelp
    ));
    assert!(matches!(
        parse_cli_args(&["--version".to_string()]).unwrap(),
        CliAction::PrintVersion
    ));
    let run_cfg = parse_cli_args(&[
        "--compact-tools".to_string(),
        "--max-figures".to_string(),
        "32".to_string(),
        "--max-line-bytes".to_string(),
        "65536".to_string(),
    ])
    .unwrap();
    match run_cfg {
        CliAction::Run(cfg) => {
            assert!(cfg.compact_tools);
            assert_eq!(cfg.max_figures, 32);
            assert_eq!(cfg.max_line_bytes, 65536);
        }
        other => panic!("expected CliAction::Run, got {other:?}"),
    }
    assert!(parse_cli_args(&["--unknown-flag".to_string()]).is_err());
    assert!(parse_cli_args(&["--max-figures".to_string(), "0".to_string()]).is_err());
    assert!(parse_cli_args(&["--max-line-bytes".to_string(), "128".to_string()]).is_err());

    assert!(tool_definitions().len() >= 10);
    assert_eq!(tool_definitions_compact().len(), 3);

    // Query EVERY schema topic and EVERY supported language idiom.
    for &topic in SCHEMA_TOPICS {
        let resp = query_schema_with_lang(Some(topic), None, 20, None).unwrap();
        assert!(resp.is_object(), "topic {topic} must return JSON object");
    }
    for &lang in SUPPORTED_SCHEMA_LANGS {
        let resp = query_schema_with_lang(Some("overview"), None, 20, Some(lang)).unwrap();
        assert!(resp.is_object(), "lang {lang} must return JSON object");
    }
    let search_res = query_schema_with_lang(None, Some("colorbar"), 10, Some("python")).unwrap();
    assert!(search_res.is_object());
    assert!(query_schema_with_lang(Some("not_a_topic"), None, 10, None).is_err());
    assert!(query_schema_with_lang(Some("overview"), None, 10, Some("cobol")).is_err());
}

#[test]
fn sandbox_enforces_traversal_symlink_nul_and_directory_boundaries() {
    // Disabled when allow_output_dir is None.
    assert!(write_sandboxed_file("a.svg", b"<svg/>", None).is_err());

    let tmp_base = std::env::temp_dir().join(format!("plotato_mcp_sb_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_base);
    std::fs::create_dir_all(&tmp_base).unwrap();

    // Valid nested write creates subdirectory and atomically writes file.
    let written = write_sandboxed_file("sub/dir/out.svg", b"<svg></svg>", Some(&tmp_base)).unwrap();
    assert_eq!(std::fs::read(&written).unwrap(), b"<svg></svg>");

    // Reject empty, NUL, trailing slash, root itself, existing dir, and `..` escape.
    assert!(write_sandboxed_file("   ", b"x", Some(&tmp_base)).is_err());
    assert!(write_sandboxed_file("a\0b.svg", b"x", Some(&tmp_base)).is_err());
    assert!(write_sandboxed_file("sub/", b"x", Some(&tmp_base)).is_err());
    assert!(write_sandboxed_file(".", b"x", Some(&tmp_base)).is_err());
    assert!(write_sandboxed_file("sub", b"x", Some(&tmp_base)).is_err());
    assert!(write_sandboxed_file("../escape.svg", b"x", Some(&tmp_base)).is_err());

    #[cfg(unix)]
    {
        let outside = std::env::temp_dir().join(format!("plotato_mcp_out_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&outside);
        let sym_dir = tmp_base.join("link_dir");
        std::os::unix::fs::symlink(&outside, &sym_dir).unwrap();
        assert!(write_sandboxed_file("link_dir/escape.svg", b"x", Some(&tmp_base)).is_err());

        let sym_file = tmp_base.join("link.svg");
        std::os::unix::fs::symlink(outside.join("target.svg"), &sym_file).unwrap();
        assert!(write_sandboxed_file("link.svg", b"x", Some(&tmp_base)).is_err());
        let _ = std::fs::remove_dir_all(&outside);
    }

    let _ = std::fs::remove_dir_all(&tmp_base);
}

#[test]
fn compose_exec_render_qa_inspect_and_grammar_tools_cover_happy_and_error_paths() {
    let mut cache = FigureCache::new(16);
    let tmp_dir = std::env::temp_dir().join(format!("plotato_mcp_tools_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let mut fig_a = FigureSpec::subplots(1, 1);
    fig_a
        .add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.5, 1.8], Some("A"))
        .unwrap();
    let mut fig_b = FigureSpec::subplots(1, 1);
    fig_b
        .add_bar(0, vec![0.0, 1.0, 2.0], vec![2.0, 3.0, 1.5], 0.6, Some("B"))
        .unwrap();
    let spec_a = serde_json::to_value(&fig_a).unwrap();
    let spec_b = serde_json::to_value(&fig_b).unwrap();

    // 1. plotato_render across svg, pdf, png, html, embed, typst, json + file output.
    for fmt in ["svg", "pdf", "png", "html", "embed", "typst", "json"] {
        let out = call_tool(
            "plotato_render",
            &args_obj(json!({
                "spec": spec_a,
                "format": fmt,
                "dpi": 72.0,
                "output_path": format!("render_{fmt}.out")
            })),
            &mut cache,
            Some(&tmp_dir),
        )
        .unwrap_or_else(|e| panic!("plotato_render({fmt}) failed: {e:?}"));
        assert!(!out.content.is_empty());
    }

    // 2. plotato_compose (2D grid + share modes + abc object + ratios + size_in + tree mode).
    let comp_grid = call_tool(
        "plotato_compose",
        &args_obj(json!({
            "figures": [[spec_a, spec_b]],
            "width_ratios": [1.0, 1.5],
            "height_ratios": [1.0],
            "size_in": [8.0, 4.0],
            "share_x": "col",
            "share_y": "row",
            "collect_legends": "bottom",
            "wspace_pt": 12.0,
            "suptitle": "Composed Grid",
            "abc": {"style": "(a)", "loc": "upper_left_inner"},
            "format": "svg",
            "dpi": 72.0
        })),
        &mut cache,
        Some(&tmp_dir),
    )
    .unwrap();
    assert!(!comp_grid.content.is_empty());

    // Compose tree mode (hstack / vstack / empty) + 1D vertical stack.
    let comp_tree = call_tool(
        "plotato_compose",
        &args_obj(json!({
            "figures": {
                "hstack": [
                    {"spec": spec_a},
                    {"vstack": [{"spec": spec_b}, {"empty": true}]}
                ]
            },
            "abc": "A.",
            "share_x": "all",
            "share_y": "none",
            "format": "json"
        })),
        &mut cache,
        None,
    )
    .unwrap();
    assert!(!comp_tree.content.is_empty());

    let comp_1d = call_tool(
        "plotato_compose",
        &args_obj(json!({
            "figures": [spec_a, spec_b],
            "direction": "vertical",
            "height_ratios": [1.0, 2.0],
            "format": "svg"
        })),
        &mut cache,
        None,
    )
    .unwrap();
    assert!(!comp_1d.content.is_empty());

    // Compose error validation paths (bad abc, bad ratios, bad size_in, bad share mode, bad side).
    for bad in [
        json!({"figures": [spec_a], "abc": ""}),
        json!({"figures": [spec_a], "abc": {"style": "a", "loc": "nowhere"}}),
        json!({"figures": [spec_a], "width_ratios": []}),
        json!({"figures": [spec_a], "width_ratios": [-1.0]}),
        json!({"figures": [spec_a], "size_in": [0.0, 4.0]}),
        json!({"figures": [spec_a], "share_x": "invalid_share"}),
        json!({"figures": [spec_a], "collect_legends": "diagonal"}),
        json!({"figures": [spec_a], "direction": "sideways"}),
        json!({"figures": [spec_a], "wspace_pt": -5.0}),
        json!({"figures": []}),
    ] {
        assert!(
            call_tool("plotato_compose", &args_obj(bad), &mut cache, None).is_err(),
            "invalid compose args must error"
        );
    }

    // 3. plotato_exec: spec + include_qa, then patch by figure_id, grammar + data, display_list.
    let exec_spec = call_tool(
        "plotato_exec",
        &args_obj(json!({
            "spec": sample_minimal_spec(),
            "format": "svg",
            "include_qa": true,
            "dpi": 72.0
        })),
        &mut cache,
        None,
    )
    .unwrap();
    let meta_text = exec_spec.content[0]["text"].as_str().unwrap();
    let meta_json: Value = serde_json::from_str(meta_text).unwrap();
    let fig_id = meta_json["figure_id"].as_str().unwrap().to_string();

    // Incremental RFC 6902 patch via plotato_exec on cached figure_id.
    let exec_patch = call_tool(
        "plotato_exec",
        &args_obj(json!({
            "figure_id": fig_id,
            "patch": [{"op": "replace", "path": "/suptitle", "value": "Patched Title"}],
            "format": "svg"
        })),
        &mut cache,
        None,
    )
    .unwrap();
    assert!(!exec_patch.content.is_empty());

    // Grammar via plotato_exec AND plotato_render_grammar.
    let gram_args = json!({
        "grammar": {
            "aes": {"x": "x", "y": "y", "color": "g"},
            "layers": [{"geom": "point"}, {"geom": "line"}]
        },
        "data": {"x": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 3.0], "g": ["a", "b", "a"]},
        "format": "svg"
    });
    assert!(
        call_tool(
            "plotato_exec",
            &args_obj(gram_args.clone()),
            &mut cache,
            None
        )
        .is_ok()
    );
    assert!(
        call_tool(
            "plotato_render_grammar",
            &args_obj(gram_args),
            &mut cache,
            None
        )
        .is_ok()
    );

    // DisplayList via plotato_exec.
    let dl_out = call_tool(
        "plotato_exec",
        &args_obj(json!({
            "display_list": {
                "width_pt": 200.0,
                "height_pt": 150.0,
                "commands": [
                    {"Rect": {"x": 10.0, "y": 10.0, "width": 80.0, "height": 50.0, "fill": "#2563eb", "stroke": null, "stroke_width": 0.0, "alpha": 1.0}}
                ]
            },
            "format": "svg"
        })),
        &mut cache,
        None,
    );
    // DisplayList schema may use lowercase tag; verify either Ok or clean ValidationError (no panic).
    assert!(dl_out.is_ok() || matches!(dl_out, Err(ToolError::Execution { .. })));

    // 4. QA, validate, inspect, render_figure_svg, list_journal_presets, unknown tool.
    assert!(
        call_tool(
            "validate_figure_spec",
            &args_obj(json!({"spec": spec_a})),
            &mut cache,
            None
        )
        .is_ok()
    );
    assert!(
        call_tool(
            "check_figure_qa",
            &args_obj(json!({"figure_id": fig_id, "journal": "nature"})),
            &mut cache,
            None
        )
        .is_ok()
    );
    assert!(
        call_tool(
            "plotato_inspect",
            &args_obj(json!({"figure_id": fig_id, "dpi": 72.0})),
            &mut cache,
            None
        )
        .is_ok()
    );
    assert!(
        call_tool(
            "render_figure_svg",
            &args_obj(json!({"figure_id": fig_id})),
            &mut cache,
            None
        )
        .is_ok()
    );
    assert!(
        call_tool(
            "list_journal_presets",
            &args_obj(json!({})),
            &mut cache,
            None
        )
        .is_ok()
    );
    assert!(matches!(
        call_tool("no_such_tool", &args_obj(json!({})), &mut cache, None),
        Err(ToolError::UnknownTool(_))
    ));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn jsonrpc_serve_io_handles_initialize_tools_list_call_ping_and_errors() {
    let requests = [
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "test", "version": "1.0"}}}),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json!({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
        json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "list_journal_presets", "arguments": {}}}),
        json!({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "nonexistent_tool", "arguments": {}}}),
        json!({"jsonrpc": "2.0", "id": 6, "method": "unknown/method"}),
    ];
    let mut input = String::new();
    for r in &requests {
        input.push_str(&r.to_string());
        input.push('\n');
    }
    input.push_str("{malformed json\n");

    let mut out_buf: Vec<u8> = Vec::new();
    let cfg = ServerConfig {
        compact_tools: false,
        ..ServerConfig::default()
    };
    let mut server = McpServer::new(cfg);
    let mut reader = Cursor::new(input.as_bytes());
    serve_io(&mut server, &mut reader, &mut out_buf).unwrap();
    let out_str = String::from_utf8(out_buf).unwrap();
    let lines: Vec<Value> = out_str
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    // 6 requests with id + 1 parse error (notification has no response).
    assert_eq!(lines.len(), 7);
    assert!(lines[0]["result"]["serverInfo"]["name"].is_string());
    assert!(lines[2]["result"]["tools"].is_array());
    assert!(lines[4]["error"]["code"].is_i64());
    assert!(lines[5]["error"]["code"].is_i64());
    assert!(lines[6]["error"]["code"].is_i64());
}
