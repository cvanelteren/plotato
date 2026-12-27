use std::fs;
use std::io::{BufRead, BufReader, Cursor, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use plotato_core::{FIGURE_SPEC_SCHEMA_VERSION, FigureSpec, SeriesSpec};
use plotato_mcp::{McpServer, SCHEMA_TOPICS, ServerConfig, sample_minimal_spec, serve_io};
use plotato_style::{Color, LineStyle, MarkerShape};
use serde_json::{Value, json};

static DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

fn make_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "plotato_mcp_it_{tag}_{}_{}",
        std::process::id(),
        DIR_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn minimal_spec_json() -> Value {
    serde_json::to_value(sample_minimal_spec()).unwrap()
}

fn red_green_conflict_spec_json() -> Value {
    let mut spec = sample_minimal_spec();
    spec.axes[0].series.clear();
    spec.axes[0].series.push(SeriesSpec::Line {
        x: vec![0.0, 1.0, 2.0],
        y: vec![1.0, 2.0, 3.0],
        label: Some("Red".to_string()),
        color: Color::from_srgb_u8(220, 40, 40),
        linewidth: 1.5,
        linestyle: LineStyle::Solid,
        marker: MarkerShape::None,
        markersize: 4.0,
        alpha: 1.0,
        step: plotato_core::StepMode::None,
        zorder: 1,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        bounds_override: None,
        exclude_from_bounds: false,
    });
    spec.axes[0].series.push(SeriesSpec::Line {
        x: vec![0.0, 1.0, 2.0],
        y: vec![3.0, 2.0, 1.0],
        label: Some("Green".to_string()),
        color: Color::from_srgb_u8(40, 175, 50),
        linewidth: 1.5,
        linestyle: LineStyle::Solid,
        marker: MarkerShape::None,
        markersize: 4.0,
        alpha: 1.0,
        step: plotato_core::StepMode::None,
        zorder: 1,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        bounds_override: None,
        exclude_from_bounds: false,
    });
    serde_json::to_value(spec).unwrap()
}

fn call_tool_ok(server: &mut McpServer, id: u64, name: &str, arguments: Value) -> Value {
    let resp = server
        .handle_request(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": arguments
            }
        }))
        .expect("tools/call must return a response");
    assert_eq!(resp["id"], id);
    assert!(
        resp.get("error").is_none(),
        "unexpected jsonrpc error: {resp}"
    );
    assert_eq!(
        resp["result"]["isError"], false,
        "expected isError=false, got: {resp}"
    );
    resp["result"].clone()
}

fn call_tool_err(server: &mut McpServer, id: u64, name: &str, arguments: Value) -> Value {
    let resp = server
        .handle_request(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": arguments
            }
        }))
        .expect("tools/call must return a response");
    assert_eq!(resp["id"], id);
    assert_eq!(
        resp["result"]["isError"], true,
        "expected isError=true, got: {resp}"
    );
    let txt = resp["result"]["content"][0]["text"].as_str().unwrap();
    serde_json::from_str(txt).unwrap()
}

fn parse_text_block(result: &Value) -> Value {
    let txt = result["content"][0]["text"].as_str().unwrap();
    serde_json::from_str(txt).unwrap()
}

// ---------------------------------------------------------------------------
// 1. Unit / in-process tests for all 4 tools
// ---------------------------------------------------------------------------

#[test]
fn schema_covers_all_topics_and_search() {
    let mut server = McpServer::new(ServerConfig::default());

    for (i, topic) in SCHEMA_TOPICS.iter().enumerate() {
        let res = call_tool_ok(
            &mut server,
            i as u64 + 1,
            "plotato_schema",
            json!({"topic": topic}),
        );
        let doc = parse_text_block(&res);
        assert_eq!(doc["topic"], *topic);
    }

    // Default (no args) returns overview
    let def_res = call_tool_ok(&mut server, 100, "plotato_schema", json!({}));
    let def_doc = parse_text_block(&def_res);
    assert_eq!(def_doc["topic"], "overview");
    assert_eq!(def_doc["schema_version"], FIGURE_SPEC_SCHEMA_VERSION);

    // Keyword search finds colormaps, journals, and topics
    let search_res = call_tool_ok(
        &mut server,
        101,
        "plotato_schema",
        json!({"query": "nature", "limit": 10}),
    );
    let search_doc = parse_text_block(&search_res);
    assert!(
        search_doc["matches"]["journals"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_str() == Some("nature"))
    );
    assert!(
        search_doc["matches"]["themes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_str() == Some("nature"))
    );

    // Validation errors on unknown keys / bad types
    let err = call_tool_err(&mut server, 102, "plotato_schema", json!({"extra": 1}));
    assert!(err["error"].as_str().unwrap().contains("Unexpected"));

    let err = call_tool_err(&mut server, 103, "plotato_schema", json!({"limit": 0}));
    assert!(err["error"].as_str().unwrap().contains("limit"));
}

#[test]
fn render_all_formats_figure_id_reuse_transparent_and_lru_eviction() {
    let mut server = McpServer::new(ServerConfig {
        max_figures: 2,
        ..ServerConfig::default()
    });

    // Render PNG (default) from inline spec object
    let png_res = call_tool_ok(
        &mut server,
        1,
        "plotato_render",
        json!({"spec": minimal_spec_json(), "dpi": 100.0}),
    );
    let png_meta = parse_text_block(&png_res);
    assert_eq!(png_meta["ok"], true);
    assert_eq!(png_meta["format"], "png");
    assert_eq!(png_meta["schema_version"], FIGURE_SPEC_SCHEMA_VERSION);
    let fig1 = png_meta["figure_id"].as_str().unwrap().to_string();
    assert!(png_meta["bytes"].as_u64().unwrap() > 200);
    assert!(png_meta["width_px"].as_u64().unwrap() > 50);
    assert!(png_meta["height_px"].as_u64().unwrap() > 50);

    // Native MCP image content block
    assert_eq!(png_res["content"].as_array().unwrap().len(), 2);
    assert_eq!(png_res["content"][1]["type"], "image");
    assert_eq!(png_res["content"][1]["mimeType"], "image/png");
    let decoded_png = BASE64_STD
        .decode(png_res["content"][1]["data"].as_str().unwrap())
        .unwrap();
    assert_eq!(&decoded_png[..8], b"\x89PNG\r\n\x1a\n");

    // Re-render cached figure_id across svg, pdf, html, embed, typst, json
    let svg_doc = parse_text_block(&call_tool_ok(
        &mut server,
        2,
        "plotato_render",
        json!({"figure_id": &fig1, "format": "svg"}),
    ));
    assert_eq!(svg_doc["figure_id"], fig1);
    assert!(svg_doc["text"].as_str().unwrap().starts_with("<svg "));

    let pdf_doc = parse_text_block(&call_tool_ok(
        &mut server,
        3,
        "plotato_render",
        json!({"figure_id": &fig1, "format": "pdf"}),
    ));
    let pdf_bytes = BASE64_STD
        .decode(pdf_doc["data_base64"].as_str().unwrap())
        .unwrap();
    assert!(pdf_bytes.starts_with(b"%PDF-"));

    let html_doc = parse_text_block(&call_tool_ok(
        &mut server,
        4,
        "plotato_render",
        json!({"figure_id": &fig1, "format": "html"}),
    ));
    assert!(
        html_doc["text"]
            .as_str()
            .unwrap()
            .starts_with("<!doctype html>")
    );

    let embed_doc = parse_text_block(&call_tool_ok(
        &mut server,
        5,
        "plotato_render",
        json!({"figure_id": &fig1, "format": "embed", "transparent": true}),
    ));
    assert!(
        embed_doc["text"]
            .as_str()
            .unwrap()
            .contains("plotato-embed")
    );

    let typst_doc = parse_text_block(&call_tool_ok(
        &mut server,
        6,
        "plotato_render",
        json!({"figure_id": &fig1, "format": "typst"}),
    ));
    assert!(typst_doc["text"].as_str().unwrap().contains("#set page("));

    let json_doc = parse_text_block(&call_tool_ok(
        &mut server,
        7,
        "plotato_render",
        json!({"figure_id": &fig1, "format": "json"}),
    ));
    let rt_spec = FigureSpec::from_json(json_doc["text"].as_str().unwrap()).unwrap();
    assert_eq!(rt_spec.schema_version, FIGURE_SPEC_SCHEMA_VERSION);

    // Render from JSON string spec + test transparent PNG
    let spec_str = serde_json::to_string(&minimal_spec_json()).unwrap();
    let fig2_res = call_tool_ok(
        &mut server,
        8,
        "plotato_render",
        json!({"spec": spec_str, "format": "png", "dpi": 96.0, "transparent": true}),
    );
    let fig2 = parse_text_block(&fig2_res)["figure_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_ne!(fig1, fig2);

    // Touch fig1 so fig2 becomes LRU, then insert fig3 -> fig2 evicted!
    let _ = call_tool_ok(
        &mut server,
        9,
        "plotato_render",
        json!({"figure_id": &fig1, "format": "json"}),
    );
    let fig3 = parse_text_block(&call_tool_ok(
        &mut server,
        10,
        "plotato_render",
        json!({"spec": minimal_spec_json(), "format": "json"}),
    ))["figure_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(server.cached_figure_count(), 2);
    assert_ne!(fig3, fig1);

    let evict_err = call_tool_err(
        &mut server,
        11,
        "plotato_render",
        json!({"figure_id": &fig2, "format": "svg"}),
    );
    assert_eq!(evict_err["error_type"], "NotFoundError");
}

#[test]
fn render_strict_argument_validation() {
    let mut server = McpServer::new(ServerConfig::default());

    // Neither spec nor figure_id
    assert!(
        call_tool_err(&mut server, 1, "plotato_render", json!({}))["error"]
            .as_str()
            .unwrap()
            .contains("exactly one")
    );
    // Both spec and figure_id
    assert!(
        call_tool_err(
            &mut server,
            2,
            "plotato_render",
            json!({"spec": minimal_spec_json(), "figure_id": "fig_1"})
        )["error"]
            .as_str()
            .unwrap()
            .contains("exactly one")
    );
    // Unknown extra key
    assert!(
        call_tool_err(
            &mut server,
            3,
            "plotato_render",
            json!({"spec": minimal_spec_json(), "bogus": true})
        )["error"]
            .as_str()
            .unwrap()
            .contains("Unexpected")
    );
    // JSON null where bool is expected
    assert!(
        call_tool_err(
            &mut server,
            4,
            "plotato_render",
            json!({"spec": minimal_spec_json(), "transparent": null})
        )["error"]
            .as_str()
            .unwrap()
            .contains("boolean")
    );
    // Out-of-range DPI
    assert!(
        call_tool_err(
            &mut server,
            5,
            "plotato_render",
            json!({"spec": minimal_spec_json(), "dpi": 0.0})
        )["error"]
            .as_str()
            .unwrap()
            .contains("dpi")
    );
    assert!(
        call_tool_err(
            &mut server,
            6,
            "plotato_render",
            json!({"spec": minimal_spec_json(), "dpi": 2000.0})
        )["error"]
            .as_str()
            .unwrap()
            .contains("dpi")
    );
    // Unsupported schema_version (0 and 2)
    let mut bad_v0 = minimal_spec_json();
    bad_v0["schema_version"] = json!(0);
    assert!(
        call_tool_err(&mut server, 7, "plotato_render", json!({"spec": bad_v0}))["error"]
            .as_str()
            .unwrap()
            .contains("schema_version")
    );
    let mut bad_v2 = minimal_spec_json();
    bad_v2["schema_version"] = json!(2);
    assert!(
        call_tool_err(&mut server, 8, "plotato_render", json!({"spec": bad_v2}))["error"]
            .as_str()
            .unwrap()
            .contains("schema_version")
    );
}

#[test]
fn compose_mixed_figure_id_inline_spec_and_spacer_plus_errors() {
    let mut server = McpServer::new(ServerConfig::default());

    let fig1 = parse_text_block(&call_tool_ok(
        &mut server,
        1,
        "plotato_render",
        json!({"spec": minimal_spec_json(), "format": "json"}),
    ))["figure_id"]
        .as_str()
        .unwrap()
        .to_string();

    // 2D grid combining cached figure_id, inline FigureSpec, and null Spacer
    let comp_res = call_tool_ok(
        &mut server,
        2,
        "plotato_compose",
        json!({
            "figures": [
                [&fig1, minimal_spec_json()],
                [minimal_spec_json(), null]
            ],
            "abc": "(a)",
            "suptitle": "Composed Plate",
            "collect_legends": "bottom",
            "wspace_pt": 14.0,
            "hspace_pt": 14.0,
            "width_ratios": [1.5, 1.0],
            "height_ratios": [1.0, 1.0],
            "share_x": "none",
            "share_y": "none",
            "format": "svg"
        }),
    );
    let comp_doc = parse_text_block(&comp_res);
    assert_eq!(comp_doc["ok"], true);
    assert_eq!(comp_doc["axes_count"], 3);
    assert_eq!(comp_doc["grid"]["nrows"], 2);
    assert_eq!(comp_doc["grid"]["ncols"], 2);
    let plate_id = comp_doc["figure_id"].as_str().unwrap();
    assert_ne!(plate_id, fig1);
    let svg = comp_doc["text"].as_str().unwrap();
    assert!(svg.starts_with("<svg "));
    assert!(svg.contains("Composed Plate"));
    assert!(svg.contains("(a)"));

    // Tree composition ({vstack: [{hstack: [...]}, ...]})
    let tree_res = call_tool_ok(
        &mut server,
        3,
        "plotato_compose",
        json!({
            "figures": {
                "vstack": [
                    {"hstack": [&fig1, null], "ratios": [2.0, 1.0]},
                    minimal_spec_json()
                ],
                "ratios": [1.0, 1.2]
            },
            "format": "png",
            "dpi": 96.0
        }),
    );
    assert_eq!(tree_res["content"].as_array().unwrap().len(), 2);
    assert_eq!(tree_res["content"][1]["type"], "image");

    // Error cases: empty array, unknown figure_id, extra key, null bool
    assert!(
        call_tool_err(&mut server, 4, "plotato_compose", json!({"figures": []}))["error"]
            .as_str()
            .unwrap()
            .contains("empty")
    );
    assert_eq!(
        call_tool_err(
            &mut server,
            5,
            "plotato_compose",
            json!({"figures": ["fig_999"]})
        )["error_type"],
        "NotFoundError"
    );
    assert!(
        call_tool_err(
            &mut server,
            6,
            "plotato_compose",
            json!({"figures": [&fig1], "unknown_opt": 1})
        )["error"]
            .as_str()
            .unwrap()
            .contains("Unexpected")
    );
    assert!(
        call_tool_err(
            &mut server,
            7,
            "plotato_compose",
            json!({"figures": [&fig1], "transparent": null})
        )["error"]
            .as_str()
            .unwrap()
            .contains("boolean")
    );
}

#[test]
fn inspect_with_cvd_journal_and_simulated_cvd_png() {
    let mut server = McpServer::new(ServerConfig::default());

    // Render red-green conflicting figure and inspect by figure_id
    let fid = parse_text_block(&call_tool_ok(
        &mut server,
        1,
        "plotato_render",
        json!({"spec": red_green_conflict_spec_json(), "format": "json"}),
    ))["figure_id"]
        .as_str()
        .unwrap()
        .to_string();

    let insp_res = call_tool_ok(
        &mut server,
        2,
        "plotato_inspect",
        json!({
            "figure_id": &fid,
            "cvd": true,
            "cvd_severity": 1.0,
            "journal": "nature",
            "simulate_cvd": "deuteranopia",
            "dpi": 96.0
        }),
    );

    // Structured JSON text block + simulated CVD PNG image block
    assert_eq!(insp_res["content"].as_array().unwrap().len(), 2);
    let doc = parse_text_block(&insp_res);
    assert_eq!(doc["figure_id"], fid);
    assert_eq!(doc["journal"], "nature");
    assert_eq!(doc["schema_version"], FIGURE_SPEC_SCHEMA_VERSION);
    assert_eq!(doc["layout"]["axes_count"], 1);
    assert_eq!(doc["layout"]["series_count"], 2);
    assert_eq!(doc["simulated_cvd"]["mode"], "deuteranopia");

    let findings = doc["findings"].as_array().unwrap();
    assert!(
        findings
            .iter()
            .any(|f| f["code"].as_str() == Some("cvd_palette_conflict")),
        "expected cvd_palette_conflict finding, got: {findings:?}"
    );

    assert_eq!(insp_res["content"][1]["type"], "image");
    assert_eq!(insp_res["content"][1]["mimeType"], "image/png");
    let png = BASE64_STD
        .decode(insp_res["content"][1]["data"].as_str().unwrap())
        .unwrap();
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

    // Validation errors: null cvd, out-of-range severity, bad min_font_pt, unknown journal, bad simulate_cvd
    assert!(
        call_tool_err(
            &mut server,
            3,
            "plotato_inspect",
            json!({"figure_id": &fid, "cvd": null})
        )["error"]
            .as_str()
            .unwrap()
            .contains("boolean")
    );
    assert!(
        call_tool_err(
            &mut server,
            4,
            "plotato_inspect",
            json!({"figure_id": &fid, "cvd_severity": 1.5})
        )["error"]
            .as_str()
            .unwrap()
            .contains("cvd_severity")
    );
    assert!(
        call_tool_err(
            &mut server,
            5,
            "plotato_inspect",
            json!({"figure_id": &fid, "min_font_pt": 0.0})
        )["error"]
            .as_str()
            .unwrap()
            .contains("min_font_pt")
    );
    assert!(
        call_tool_err(
            &mut server,
            6,
            "plotato_inspect",
            json!({"figure_id": &fid, "journal": "nonexistent_journal"})
        )["error"]
            .as_str()
            .unwrap()
            .contains("unknown journal")
    );
    assert!(
        call_tool_err(
            &mut server,
            7,
            "plotato_inspect",
            json!({"figure_id": &fid, "simulate_cvd": "ultraviolet"})
        )["error"]
            .as_str()
            .unwrap()
            .contains("simulate_cvd")
    );
}

// ---------------------------------------------------------------------------
// 2. Strict JSON-RPC 2.0 & MCP protocol tests
// ---------------------------------------------------------------------------

#[test]
fn protocol_versions_batching_ids_notifications_and_oversized_line_guard() {
    // 2025-06-18 rejects batching
    let mut srv_new = McpServer::new(ServerConfig::default());
    let init = srv_new
        .handle_request(&json!({
            "jsonrpc": "2.0",
            "id": "init-1",
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18"}
        }))
        .unwrap();
    assert_eq!(init["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(srv_new.protocol_version(), Some("2025-06-18"));

    // Notification emits NO response
    assert!(
        srv_new
            .handle_request(&json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            }))
            .is_none()
    );
    assert!(
        srv_new
            .handle_request(&json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized",
                "params": null
            }))
            .is_none()
    );

    // Batch rejected on 2025-06-18
    let batch_err = srv_new
        .handle_payload(&json!([
            {"jsonrpc": "2.0", "id": 1, "method": "ping"}
        ]))
        .unwrap();
    assert_eq!(batch_err["error"]["code"], -32600);

    // Empty batch rejected always
    let empty_batch = srv_new.handle_payload(&json!([])).unwrap();
    assert_eq!(empty_batch["error"]["code"], -32600);

    // 2025-03-26 supports batching (and skips notification inside batch)
    let mut srv_2503 = McpServer::new(ServerConfig::default());
    let init_old = srv_2503
        .handle_request(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26"}
        }))
        .unwrap();
    assert_eq!(init_old["result"]["protocolVersion"], "2025-03-26");

    let batch_ok = srv_2503
        .handle_payload(&json!([
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping", "params": null},
            {"jsonrpc": "2.0", "id": null, "method": "ping"}
        ]))
        .unwrap();
    let arr = batch_ok.as_array().unwrap();
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0]["id"], 2);
    assert_eq!(arr[1]["id"], Value::Null);

    // 2024-11-05 negotiation
    let mut srv_2411 = McpServer::new(ServerConfig::default());
    let init_24 = srv_2411
        .handle_request(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"}
        }))
        .unwrap();
    assert_eq!(init_24["result"]["protocolVersion"], "2024-11-05");

    // Reject bool / array / object IDs
    for bad_id in [json!(true), json!([1]), json!({"a": 1})] {
        let r = srv_new
            .handle_request(&json!({"jsonrpc": "2.0", "id": bad_id, "method": "ping"}))
            .unwrap();
        assert_eq!(r["error"]["code"], -32600);
    }

    // Strict params validation on tools/call (must be object, not null/array)
    for bad_params in [json!(null), json!([]), json!("str")] {
        let r = srv_new
            .handle_request(&json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": bad_params
            }))
            .unwrap();
        assert_eq!(r["error"]["code"], -32602);
    }

    // Unknown tool name -> -32602
    let unk_tool = srv_new
        .handle_request(&json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "no_such_tool", "arguments": {}}
        }))
        .unwrap();
    assert_eq!(unk_tool["error"]["code"], -32602);

    // Unknown method -> -32601
    let unk_method = srv_new
        .handle_request(&json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "resources/list"
        }))
        .unwrap();
    assert_eq!(unk_method["error"]["code"], -32601);

    // Oversized line guard via serve_io keeps server alive for next line!
    let mut srv_small = McpServer::new(ServerConfig {
        max_line_bytes: 1024,
        ..ServerConfig::default()
    });
    let oversized = format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"{}\"}}\n",
        "x".repeat(2048)
    );
    let follow_up = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n";
    let input = format!("{oversized}{follow_up}");
    let mut reader = Cursor::new(input.into_bytes());
    let mut output = Vec::new();
    serve_io(&mut srv_small, &mut reader, &mut output).unwrap();
    let out_str = String::from_utf8(output).unwrap();
    let lines: Vec<Value> = out_str
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["error"]["code"], -32600);
    assert_eq!(lines[1]["id"], 2);
    assert_eq!(lines[1]["result"], json!({}));

    // Content-Length framing support (both Content-Length first and Content-Type first)
    let body = "{\"jsonrpc\":\"2.0\",\"id\":77,\"method\":\"ping\"}";
    let framed = format!(
        "Content-Type: application/vscode-jsonrpc; charset=utf-8\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let mut cl_reader = Cursor::new(framed.into_bytes());
    let mut cl_out = Vec::new();
    serve_io(&mut srv_small, &mut cl_reader, &mut cl_out).unwrap();
    let cl_str = String::from_utf8(cl_out).unwrap();
    assert!(cl_str.starts_with("Content-Length: "));
    let cl_body = cl_str.split("\r\n\r\n").nth(1).unwrap();
    let cl_val: Value = serde_json::from_str(cl_body).unwrap();
    assert_eq!(cl_val["id"], 77);
}

// ---------------------------------------------------------------------------
// 3. Output-directory sandbox tests via MCP tool calls
// ---------------------------------------------------------------------------

#[test]
fn output_dir_sandbox_via_render_tool() {
    // Disabled by default when allow_output_dir is None
    let mut srv_disabled = McpServer::new(ServerConfig::default());
    let err = call_tool_err(
        &mut srv_disabled,
        1,
        "plotato_render",
        json!({"spec": minimal_spec_json(), "format": "svg", "output_path": "plot.svg"}),
    );
    assert_eq!(err["error_type"], "PermissionError");
    assert!(
        err["error"]
            .as_str()
            .unwrap()
            .contains("--allow-output-dir")
    );

    // Enabled with allow_output_dir
    let root = make_temp_dir("mcp_out");
    let mut srv = McpServer::new(ServerConfig {
        allow_output_dir: Some(root.clone()),
        ..ServerConfig::default()
    });

    // Valid nested relative write
    let ok_doc = parse_text_block(&call_tool_ok(
        &mut srv,
        2,
        "plotato_render",
        json!({
            "spec": minimal_spec_json(),
            "format": "svg",
            "output_path": "nested/fig1.svg",
            "return_content": false
        }),
    ));
    let written = PathBuf::from(ok_doc["output_path"].as_str().unwrap());
    assert!(written.exists());
    assert!(fs::read_to_string(&written).unwrap().starts_with("<svg "));
    assert!(ok_doc.get("text").is_none());

    // Blocked traversal
    let trav = call_tool_err(
        &mut srv,
        3,
        "plotato_render",
        json!({
            "spec": minimal_spec_json(),
            "format": "svg",
            "output_path": "../escape.svg"
        }),
    );
    assert_eq!(trav["error_type"], "PermissionError");

    // Blocked output_path == allow_output_dir
    let self_dir = call_tool_err(
        &mut srv,
        4,
        "plotato_render",
        json!({
            "spec": minimal_spec_json(),
            "format": "svg",
            "output_path": root.to_string_lossy()
        }),
    );
    assert_eq!(self_dir["error_type"], "PermissionError");

    // Blocked symlink escape on Unix
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let outside = make_temp_dir("mcp_outside");
        let link = root.join("sym_out");
        symlink(&outside, &link).unwrap();
        let sym_err = call_tool_err(
            &mut srv,
            5,
            "plotato_render",
            json!({
                "spec": minimal_spec_json(),
                "format": "svg",
                "output_path": "sym_out/pwn.svg"
            }),
        );
        assert_eq!(sym_err["error_type"], "PermissionError");
        assert!(!outside.join("pwn.svg").exists());
        let _ = fs::remove_dir_all(&outside);
    }

    let _ = fs::remove_dir_all(&root);
}

// ---------------------------------------------------------------------------
// 4. End-to-end real subprocess stdio integration test
// ---------------------------------------------------------------------------

#[test]
fn subprocess_stdio_end_to_end_lifecycle_and_latency() {
    let bin = env!("CARGO_BIN_EXE_plotato-mcp");

    // Check --version CLI flag
    let ver_out = Command::new(bin).arg("--version").output().unwrap();
    assert!(ver_out.status.success());
    let ver_str = String::from_utf8(ver_out.stdout).unwrap();
    assert_eq!(
        ver_str.trim(),
        format!("plotato-mcp {}", env!("CARGO_PKG_VERSION"))
    );

    // Check --help CLI flag
    let help_out = Command::new(bin).arg("--help").output().unwrap();
    assert!(help_out.status.success());
    let help_str = String::from_utf8(help_out.stdout).unwrap();
    assert!(help_str.contains("--allow-output-dir"));
    assert!(help_str.contains("--max-figures"));
    assert!(help_str.contains("--max-line-bytes"));

    // Spawn live MCP stdio subprocess
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn plotato-mcp");

    let mut child_in = child.stdin.take().unwrap();
    let mut child_out = BufReader::new(child.stdout.take().unwrap());

    fn send_recv(
        child_in: &mut std::process::ChildStdin,
        child_out: &mut BufReader<std::process::ChildStdout>,
        msg: Value,
    ) -> Value {
        let line = serde_json::to_string(&msg).unwrap();
        writeln!(child_in, "{line}").unwrap();
        child_in.flush().unwrap();
        let mut resp_line = String::new();
        let n = child_out.read_line(&mut resp_line).unwrap();
        assert!(n > 0, "unexpected EOF from plotato-mcp");
        serde_json::from_str(&resp_line).unwrap()
    }

    // 1. initialize
    let init = send_recv(
        &mut child_in,
        &mut child_out,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "clientInfo": {"name": "integration-test", "version": "1.0"}
            }
        }),
    );
    assert_eq!(init["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(init["result"]["serverInfo"]["name"], "plotato-mcp");

    // 2. notifications/initialized (must produce NO output!)
    writeln!(
        child_in,
        "{}",
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
    )
    .unwrap();
    child_in.flush().unwrap();

    // 3. tools/list
    let listed = send_recv(
        &mut child_in,
        &mut child_out,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list"
        }),
    );
    let tools = listed["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 9);
    let tool_names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(
        tool_names,
        vec![
            "plotato_schema",
            "plotato_render",
            "plotato_compose",
            "plotato_inspect",
            "validate_figure_spec",
            "check_figure_qa",
            "render_figure_svg",
            "list_journal_presets",
            "plotato_render_grammar",
        ]
    );

    // 4. plotato_render (cold + warm)
    let t_cold = Instant::now();
    let render1 = send_recv(
        &mut child_in,
        &mut child_out,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "plotato_render",
                "arguments": {"spec": minimal_spec_json(), "format": "png", "dpi": 150.0}
            }
        }),
    );
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(render1["result"]["isError"], false);
    assert_eq!(render1["result"]["content"][1]["type"], "image");
    let r1_meta: Value =
        serde_json::from_str(render1["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let fid1 = r1_meta["figure_id"].as_str().unwrap().to_string();

    let t_warm = Instant::now();
    let render_warm = send_recv(
        &mut child_in,
        &mut child_out,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "plotato_render",
                "arguments": {"figure_id": &fid1, "format": "png", "dpi": 150.0}
            }
        }),
    );
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(render_warm["result"]["isError"], false);

    // 5. plotato_inspect(cvd=true, simulate_cvd="deuteranopia")
    let t_insp = Instant::now();
    let insp = send_recv(
        &mut child_in,
        &mut child_out,
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "plotato_inspect",
                "arguments": {
                    "figure_id": &fid1,
                    "cvd": true,
                    "simulate_cvd": "deuteranopia",
                    "dpi": 120.0
                }
            }
        }),
    );
    let insp_ms = t_insp.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(insp["result"]["isError"], false);
    assert_eq!(insp["result"]["content"].as_array().unwrap().len(), 2);
    assert_eq!(insp["result"]["content"][1]["type"], "image");
    let insp_meta: Value =
        serde_json::from_str(insp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(insp_meta["simulated_cvd"]["mode"], "deuteranopia");

    // 6. plotato_compose
    let comp = send_recv(
        &mut child_in,
        &mut child_out,
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "plotato_compose",
                "arguments": {
                    "figures": [&fid1, minimal_spec_json(), null],
                    "abc": "(a)",
                    "suptitle": "End-to-End Subprocess Plate",
                    "format": "svg"
                }
            }
        }),
    );
    assert_eq!(comp["result"]["isError"], false);
    let comp_meta: Value =
        serde_json::from_str(comp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(comp_meta["axes_count"], 2);
    assert!(
        comp_meta["text"]
            .as_str()
            .unwrap()
            .contains("End-to-End Subprocess Plate")
    );

    // 7. ping
    let ping = send_recv(
        &mut child_in,
        &mut child_out,
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "ping"
        }),
    );
    assert_eq!(ping["id"], 7);
    assert_eq!(ping["result"], json!({}));

    drop(child_in);
    let status = child.wait().unwrap();
    assert!(status.success(), "plotato-mcp exited with {status}");

    eprintln!(
        "[plotato-mcp subprocess] cold_render={cold_ms:.2} ms, warm_render={warm_ms:.2} ms, inspect+cvd={insp_ms:.2} ms"
    );
}

// ---------------------------------------------------------------------------
// 5. Permanent QA regression tests (framing, cache safety, nested counts, tree ratios, schema caps)
// ---------------------------------------------------------------------------

#[test]
fn framing_rejects_oversized_or_invalid_headers_without_body_replay_and_reports_truncated_eof() {
    // 1. Oversized first Content-Length header -> single framed -32600, body never replayed
    let ping = "{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":\"ping\"}";
    let wire1 = format!(
        "Content-Length:{}{}\r\n\r\n{}",
        " ".repeat(1025),
        ping.len(),
        ping
    );
    let mut srv = McpServer::new(ServerConfig {
        max_line_bytes: 1024,
        ..ServerConfig::default()
    });
    let mut out1 = Vec::new();
    serve_io(&mut srv, &mut Cursor::new(wire1.into_bytes()), &mut out1).unwrap();
    let s1 = String::from_utf8(out1).unwrap();
    assert!(s1.starts_with("Content-Length: "));
    assert_eq!(
        s1.matches("Content-Length: ").count(),
        1,
        "expected exactly one framed reply, got: {s1}"
    );
    let body1: Value = serde_json::from_str(s1.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(body1["error"]["code"], -32600);

    // 2. Oversized second Content-Length header after Content-Type -> single framed -32600
    let wire2 = format!(
        "Content-Type: application/json\r\nContent-Length:{}{}\r\n\r\n{}",
        " ".repeat(1025),
        ping.len(),
        ping
    );
    let mut out2 = Vec::new();
    serve_io(&mut srv, &mut Cursor::new(wire2.into_bytes()), &mut out2).unwrap();
    let s2 = String::from_utf8(out2).unwrap();
    assert!(s2.starts_with("Content-Length: "));
    assert_eq!(s2.matches("Content-Length: ").count(), 1);
    let body2: Value = serde_json::from_str(s2.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(body2["error"]["code"], -32600);

    // 3. Invalid Content-Length followed by newline ping -> single framed -32600, ping not executed
    let wire3 = format!("Content-Length: invalid\r\n\r\n{ping}\n");
    let mut out3 = Vec::new();
    serve_io(&mut srv, &mut Cursor::new(wire3.into_bytes()), &mut out3).unwrap();
    let s3 = String::from_utf8(out3).unwrap();
    assert!(s3.starts_with("Content-Length: "));
    assert_eq!(s3.matches("Content-Length: ").count(), 1);
    let body3: Value = serde_json::from_str(s3.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(body3["error"]["code"], -32600);

    // 4. Truncated ordinary frame at EOF -> single framed -32700 parse error
    let wire4 = format!(
        "Content-Length: {}\r\n\r\n{}",
        ping.len(),
        &ping[..ping.len() - 1]
    );
    let mut out4 = Vec::new();
    serve_io(&mut srv, &mut Cursor::new(wire4.into_bytes()), &mut out4).unwrap();
    let s4 = String::from_utf8(out4).unwrap();
    assert!(s4.starts_with("Content-Length: "));
    let body4: Value = serde_json::from_str(s4.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(body4["error"]["code"], -32700);
}

#[test]
fn failed_render_and_compose_writes_do_not_evict_existing_cache_handles() {
    for mode in ["render", "compose"] {
        let mut srv = McpServer::new(ServerConfig {
            max_figures: 1,
            allow_output_dir: None,
            ..ServerConfig::default()
        });

        let seed = parse_text_block(&call_tool_ok(
            &mut srv,
            1,
            "plotato_render",
            json!({"spec": minimal_spec_json(), "format": "json", "return_content": false}),
        ));
        assert_eq!(seed["figure_id"], "fig_1");

        let err = if mode == "render" {
            call_tool_err(
                &mut srv,
                2,
                "plotato_render",
                json!({"spec": minimal_spec_json(), "format": "json", "output_path": "a.json"}),
            )
        } else {
            call_tool_err(
                &mut srv,
                2,
                "plotato_compose",
                json!({"figures": ["fig_1", null], "format": "json", "output_path": "a.json"}),
            )
        };
        assert_eq!(err["error_type"], "PermissionError");

        // fig_1 must still be cached and inspectable; fig_2 must NOT exist
        let insp = parse_text_block(&call_tool_ok(
            &mut srv,
            3,
            "plotato_inspect",
            json!({"figure_id": "fig_1"}),
        ));
        assert_eq!(insp["figure_id"], "fig_1");

        let miss = call_tool_err(
            &mut srv,
            4,
            "plotato_inspect",
            json!({"figure_id": "fig_2"}),
        );
        assert_eq!(miss["error_type"], "NotFoundError");
    }
}

#[test]
fn inspect_counts_nested_series_consistently_with_summary() {
    let mut srv = McpServer::new(ServerConfig::default());
    let base = minimal_spec_json();
    let color = base["axes"][0]["series"][0]["Line"]["color"].clone();

    for kind in ["twin_x", "twin_y", "extra_twins", "panels", "insets"] {
        let mut s = base.clone();
        let mut nested = s["axes"][0].clone();
        nested["id"] = json!(10);
        nested["config"]["title"] = Value::Null;
        s["axes"][0][kind] = match kind {
            "panels" => json!([{"side": "Right", "width_pt": 50.0, "pad_pt": 5.0, "axes": nested}]),
            "insets" => json!([{
                "bounds_frac": [0.1, 0.1, 0.4, 0.4],
                "indicate_zoom": false,
                "indicator_color": color,
                "axes": nested
            }]),
            "extra_twins" => json!([nested]),
            _ => nested,
        };

        let doc = parse_text_block(&call_tool_ok(
            &mut srv,
            1,
            "plotato_inspect",
            json!({"spec": s}),
        ));
        assert_eq!(
            doc["summary"]["series_count"], 2,
            "summary.series_count mismatch for {kind}"
        );
        assert_eq!(
            doc["layout"]["series_count"], doc["summary"]["series_count"],
            "layout.series_count mismatch for {kind}"
        );
    }
}

#[test]
fn root_tree_ratios_applied_or_rejected_and_tools_list_advertises_caps() {
    let mut srv = McpServer::new(ServerConfig::default());
    let s = minimal_spec_json();

    // Valid root hstack width_ratios
    let h_doc = parse_text_block(&call_tool_ok(
        &mut srv,
        1,
        "plotato_compose",
        json!({"figures": {"hstack": [&s, &s]}, "width_ratios": [1.0, 2.0], "format": "json"}),
    ));
    let h_spec: Value = serde_json::from_str(h_doc["text"].as_str().unwrap()).unwrap();
    let wr = h_spec["grid"]["width_ratios"].as_array().unwrap();
    assert!((wr[0].as_f64().unwrap() / wr[1].as_f64().unwrap() - 0.5).abs() < 1e-6);

    // Valid root vstack height_ratios
    let v_doc = parse_text_block(&call_tool_ok(
        &mut srv,
        2,
        "plotato_compose",
        json!({"figures": {"vstack": [&s, &s]}, "height_ratios": [1.0, 2.0], "format": "json"}),
    ));
    let v_spec: Value = serde_json::from_str(v_doc["text"].as_str().unwrap()).unwrap();
    let hr = v_spec["grid"]["height_ratios"].as_array().unwrap();
    assert!((hr[0].as_f64().unwrap() / hr[1].as_f64().unwrap() - 0.5).abs() < 1e-6);

    // Mismatched or inapplicable ratios rejected cleanly
    assert!(
        call_tool_err(
            &mut srv,
            3,
            "plotato_compose",
            json!({"figures": {"hstack": [&s, &s]}, "width_ratios": [1.0], "format": "json"})
        )["error"]
            .as_str()
            .unwrap()
            .to_ascii_lowercase()
            .contains("ratio")
    );
    assert!(
        call_tool_err(
            &mut srv,
            4,
            "plotato_compose",
            json!({"figures": {"vstack": [&s, &s]}, "width_ratios": [1.0, 2.0], "format": "json"})
        )["error"]
            .as_str()
            .unwrap()
            .to_ascii_lowercase()
            .contains("ratio")
    );

    // tools/list advertises enforced maxima 200 and 150
    let list_resp = srv
        .handle_request(&json!({"jsonrpc": "2.0", "id": 5, "method": "tools/list"}))
        .unwrap();
    let inspect_tool = list_resp["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "plotato_inspect")
        .unwrap();
    let props = &inspect_tool["inputSchema"]["properties"];
    assert_eq!(props["min_font_pt"]["maximum"], 200);
    assert_eq!(props["min_cvd_delta_e"]["maximum"], 150);
}

#[test]
fn leading_whitespace_oversized_header_emits_single_framed_error_without_body_replay() {
    let ping = "{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":\"ping\"}";
    for pad in [0usize, 49, 50, 64, 500] {
        let wire = format!(
            "{}Content-Length:{}{}\r\n\r\n{}",
            " ".repeat(pad),
            " ".repeat(1025),
            ping.len(),
            ping
        );
        let mut srv = McpServer::new(ServerConfig {
            max_line_bytes: 1024,
            ..ServerConfig::default()
        });
        let mut out = Vec::new();
        serve_io(&mut srv, &mut Cursor::new(wire.into_bytes()), &mut out).unwrap();
        let s = String::from_utf8(out).unwrap();
        assert!(
            s.starts_with("Content-Length: "),
            "pad={pad} expected framed reply, got: {s}"
        );
        assert_eq!(
            s.matches("Content-Length: ").count(),
            1,
            "pad={pad} replayed body: {s}"
        );
        let body: Value = serde_json::from_str(s.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert_eq!(body["error"]["code"], -32600);
    }
}

#[test]
fn failed_render_compose_and_inspect_do_not_promote_lru_order() {
    let s = minimal_spec_json();
    let cases: [(&str, Value); 6] = [
        (
            "plotato_render",
            json!({"figure_id": "fig_1", "format": "json", "output_path": "a.json"}),
        ),
        (
            "plotato_compose",
            json!({"figures": ["fig_1", null], "format": "json", "output_path": "a.json"}),
        ),
        (
            "plotato_compose",
            json!({"figures": [["fig_1", null]], "format": "json", "output_path": "a.json"}),
        ),
        (
            "plotato_compose",
            json!({"figures": {"vstack": [{"figure_id": "fig_1"}, null]}, "format": "json", "output_path": "a.json"}),
        ),
        (
            "plotato_compose",
            json!({"figures": ["fig_1", "missing"], "format": "json"}),
        ),
        (
            "plotato_inspect",
            json!({"figure_id": "fig_1", "journal": "bogus"}),
        ),
    ];

    for (idx, (tool_name, args)) in cases.into_iter().enumerate() {
        let mut srv = McpServer::new(ServerConfig {
            max_figures: 2,
            allow_output_dir: None,
            ..ServerConfig::default()
        });
        let r1 = parse_text_block(&call_tool_ok(
            &mut srv,
            1,
            "plotato_render",
            json!({"spec": &s, "format": "json", "return_content": false}),
        ));
        let r2 = parse_text_block(&call_tool_ok(
            &mut srv,
            2,
            "plotato_render",
            json!({"spec": &s, "format": "json", "return_content": false}),
        ));
        assert_eq!(r1["figure_id"], "fig_1");
        assert_eq!(r2["figure_id"], "fig_2");

        let _ = call_tool_err(&mut srv, 3, tool_name, args);

        let r3 = parse_text_block(&call_tool_ok(
            &mut srv,
            4,
            "plotato_render",
            json!({"spec": &s, "format": "json", "return_content": false}),
        ));
        assert_eq!(r3["figure_id"], "fig_3");

        // fig_1 must have been evicted (NOT promoted by the failed call); fig_2 & fig_3 survive.
        assert_eq!(
            call_tool_err(
                &mut srv,
                5,
                "plotato_inspect",
                json!({"figure_id": "fig_1"})
            )["error_type"],
            "NotFoundError",
            "case {idx} ({tool_name}) prematurely promoted fig_1"
        );
        assert_eq!(
            parse_text_block(&call_tool_ok(
                &mut srv,
                6,
                "plotato_inspect",
                json!({"figure_id": "fig_2"})
            ))["figure_id"],
            "fig_2"
        );
        assert_eq!(
            parse_text_block(&call_tool_ok(
                &mut srv,
                7,
                "plotato_inspect",
                json!({"figure_id": "fig_3"})
            ))["figure_id"],
            "fig_3"
        );
    }
}

#[test]
fn inspect_counts_two_level_nested_series_consistently_across_all_25_combinations() {
    let mut srv = McpServer::new(ServerConfig::default());
    let base = minimal_spec_json();
    let color = base["axes"][0]["series"][0]["Line"]["color"].clone();
    let kinds = ["twin_x", "twin_y", "panels", "insets", "extra_twins"];

    fn attach(parent: &mut Value, kind: &str, template: &Value, color: &Value, id: u64) {
        let mut child = template.clone();
        child["id"] = json!(id);
        child["config"]["title"] = Value::Null;
        child["series"][0]["Line"]["label"] = json!(format!("Line {id}"));
        parent[kind] = match kind {
            "panels" => {
                json!([{"side": "Right", "width_pt": 50.0, "pad_pt": 5.0, "axes": child}])
            }
            "insets" => json!([{
                "bounds_frac": [0.1, 0.1, 0.4, 0.4],
                "indicate_zoom": false,
                "indicator_color": color,
                "axes": child
            }]),
            "extra_twins" => json!([child]),
            _ => child,
        };
    }

    for outer in kinds {
        for inner in kinds {
            let mut s = base.clone();
            let template = base["axes"][0].clone();
            attach(&mut s["axes"][0], outer, &template, &color, 1);
            let outer_child = match outer {
                "panels" => &mut s["axes"][0]["panels"][0]["axes"],
                "insets" => &mut s["axes"][0]["insets"][0]["axes"],
                "extra_twins" => &mut s["axes"][0]["extra_twins"][0],
                _ => &mut s["axes"][0][outer],
            };
            attach(outer_child, inner, &template, &color, 2);

            let doc = parse_text_block(&call_tool_ok(
                &mut srv,
                1,
                "plotato_inspect",
                json!({"spec": s}),
            ));
            assert_eq!(
                doc["summary"]["series_count"], 3,
                "summary mismatch for {outer} -> {inner}"
            );
            assert_eq!(
                doc["layout"]["series_count"], 3,
                "layout mismatch for {outer} -> {inner}"
            );
        }
    }
}

fn unpack_framed_replies(raw: &str) -> Vec<Value> {
    let mut rest = raw;
    let mut out = Vec::new();
    while !rest.is_empty() {
        assert!(
            rest.starts_with("Content-Length: "),
            "expected framed response, got: {rest:?}"
        );
        let (hdr, after_hdr) = rest.split_once("\r\n\r\n").expect("header separator");
        let len: usize = hdr
            .strip_prefix("Content-Length: ")
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let (body, tail) = after_hdr.split_at(len);
        out.push(serde_json::from_str(body).unwrap());
        rest = tail;
    }
    out
}

#[test]
fn oversized_headers_with_known_length_recover_for_pipelined_and_sequential_requests() {
    let first = "{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":\"ping\"}";
    let second = "{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"ping\"}";
    let second_frame = format!("Content-Length: {}\r\n\r\n{}", second.len(), second);

    // 1. Spaces before colon (50, 64, 200): short valid works; oversized rejects & recovers for ping 9
    for pad in [0usize, 49, 50, 64, 200] {
        let mut srv = McpServer::new(ServerConfig {
            max_line_bytes: 1024,
            ..ServerConfig::default()
        });
        let short_wire = format!(
            "Content-Length{}: {}\r\n\r\n{}",
            " ".repeat(pad),
            first.len(),
            first
        );
        let mut short_out = Vec::new();
        serve_io(
            &mut srv,
            &mut Cursor::new(short_wire.into_bytes()),
            &mut short_out,
        )
        .unwrap();
        let short_replies = unpack_framed_replies(&String::from_utf8(short_out).unwrap());
        assert_eq!(short_replies.len(), 1);
        assert_eq!(short_replies[0]["id"], 8);
        assert_eq!(short_replies[0]["result"], json!({}));

        let over_wire = format!(
            "Content-Length{}:{}{}\r\n\r\n{}{}",
            " ".repeat(pad),
            " ".repeat(1025),
            first.len(),
            first,
            second_frame
        );
        let mut over_out = Vec::new();
        serve_io(
            &mut srv,
            &mut Cursor::new(over_wire.into_bytes()),
            &mut over_out,
        )
        .unwrap();
        let over_replies = unpack_framed_replies(&String::from_utf8(over_out).unwrap());
        assert_eq!(over_replies.len(), 2, "pad={pad} replies={over_replies:?}");
        assert_eq!(over_replies[0]["error"]["code"], -32600);
        assert_eq!(over_replies[1]["id"], 9);
        assert_eq!(over_replies[1]["result"], json!({}));
    }

    // 2. Valid Content-Length followed by oversized Content-Type -> rejects frame 1, serves ping 9
    let second_hdr_wire = format!(
        "Content-Length: {}\r\nContent-Type: {}application/json\r\n\r\n{}{}",
        first.len(),
        " ".repeat(1025),
        first,
        second_frame
    );
    let mut srv = McpServer::new(ServerConfig {
        max_line_bytes: 1024,
        ..ServerConfig::default()
    });
    let mut out = Vec::new();
    serve_io(
        &mut srv,
        &mut Cursor::new(second_hdr_wire.into_bytes()),
        &mut out,
    )
    .unwrap();
    let replies = unpack_framed_replies(&String::from_utf8(out).unwrap());
    assert_eq!(replies.len(), 2, "replies={replies:?}");
    assert_eq!(replies[0]["error"]["code"], -32600);
    assert_eq!(replies[1]["id"], 9);
    assert_eq!(replies[1]["result"], json!({}));

    // 3. Oversized Content-Type with NO Content-Length -> single framed -32600, closes cleanly
    let unknown_len_wire = format!(
        "Content-Type: {}application/json\r\n\r\n{}\n",
        " ".repeat(1025),
        first
    );
    let mut out_unk = Vec::new();
    serve_io(
        &mut srv,
        &mut Cursor::new(unknown_len_wire.into_bytes()),
        &mut out_unk,
    )
    .unwrap();
    let replies_unk = unpack_framed_replies(&String::from_utf8(out_unk).unwrap());
    assert_eq!(replies_unk.len(), 1);
    assert_eq!(replies_unk[0]["error"]["code"], -32600);

    // 4. Conflicting Content-Length headers -> single framed -32600, closes cleanly
    let conflict_wire = format!(
        "Content-Length: {}\r\nContent-Length: {}\r\n\r\n{}\n",
        first.len(),
        first.len() + 10,
        first
    );
    let mut out_conf = Vec::new();
    serve_io(
        &mut srv,
        &mut Cursor::new(conflict_wire.into_bytes()),
        &mut out_conf,
    )
    .unwrap();
    let replies_conf = unpack_framed_replies(&String::from_utf8(out_conf).unwrap());
    assert_eq!(replies_conf.len(), 1);
    assert_eq!(replies_conf[0]["error"]["code"], -32600);
}

#[test]
fn subprocess_recovers_sequentially_after_oversized_first_and_second_headers() {
    let bin = env!("CARGO_BIN_EXE_plotato-mcp");
    let first = "{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":\"ping\"}";
    let second = "{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"ping\"}";
    let second_frame = format!("Content-Length: {}\r\n\r\n{}", second.len(), second);

    let cases = [
        format!(
            "{}Content-Length: {}\r\n\r\n{}",
            " ".repeat(1025),
            first.len(),
            first
        ),
        format!(
            "Content-Length: {}\r\nContent-Type: {}application/json\r\n\r\n{}",
            first.len(),
            " ".repeat(1025),
            first
        ),
    ];

    fn read_framed_reply(out: &mut BufReader<std::process::ChildStdout>) -> Value {
        let mut hdr = String::new();
        assert!(out.read_line(&mut hdr).unwrap() > 0, "unexpected EOF");
        let len: usize = hdr
            .trim()
            .strip_prefix("Content-Length:")
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let mut sep = String::new();
        out.read_line(&mut sep).unwrap();
        assert!(sep.trim().is_empty());
        let mut buf = vec![0u8; len];
        std::io::Read::read_exact(out, &mut buf).unwrap();
        serde_json::from_slice(&buf).unwrap()
    }

    for rejected_first in cases {
        let mut child = Command::new(bin)
            .args(["--max-line-bytes=1024"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn plotato-mcp");

        let mut child_in = child.stdin.take().unwrap();
        let mut child_out = BufReader::new(child.stdout.take().unwrap());

        child_in.write_all(rejected_first.as_bytes()).unwrap();
        child_in.flush().unwrap();
        let err_reply = read_framed_reply(&mut child_out);
        assert_eq!(err_reply["error"]["code"], -32600);

        // Now send the second request sequentially AFTER reading the error reply!
        child_in.write_all(second_frame.as_bytes()).unwrap();
        child_in.flush().unwrap();
        let ok_reply = read_framed_reply(&mut child_out);
        assert_eq!(ok_reply["id"], 9);
        assert_eq!(ok_reply["result"], json!({}));

        drop(child_in);
        let status = child.wait().unwrap();
        assert!(status.success());
    }
}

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
