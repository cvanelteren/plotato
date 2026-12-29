use std::io::Cursor;

use plotato_mcp::{McpServer, ServerConfig, serve_io};
use serde_json::json;

fn call_tool(
    server: &mut McpServer,
    name: &str,
    arguments: serde_json::Value,
) -> serde_json::Value {
    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": { "name": name, "arguments": arguments }
    });
    server.handle_payload(&req).expect("tool response")
}

#[test]
fn mcp_protocol_content_length_framing_compact_tools_and_error_handling() {
    let cfg = ServerConfig {
        compact_tools: true,
        ..ServerConfig::default()
    };
    let mut server = McpServer::new(cfg);

    // Initialize + tools/list in compact mode + notifications + unknown method
    let init = server
        .handle_payload(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26", "clientInfo": { "name": "test", "version": "1" } }
        }))
        .unwrap();
    assert!(init.get("result").is_some());
    assert_eq!(server.protocol_version(), Some("2025-03-26"));

    let listed = server
        .handle_payload(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {}
        }))
        .unwrap();
    let tools = listed["result"]["tools"].as_array().unwrap();
    assert!(!tools.is_empty());

    // Notification (no id) returns None
    assert!(
        server
            .handle_payload(&json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            }))
            .is_none()
    );

    // Ping + unknown method + malformed JSON string
    let ping = server
        .handle_payload(&json!({"jsonrpc": "2.0", "id": 3, "method": "ping"}))
        .unwrap();
    assert!(ping.get("result").is_some());
    let unk = server
        .handle_payload(&json!({"jsonrpc": "2.0", "id": 4, "method": "no/such/method"}))
        .unwrap();
    assert!(unk.get("error").is_some());
    let bad = server.handle_json_str("{not valid json").unwrap();
    assert!(bad.get("error").is_some());

    // Content-Length LSP-style framed stdio transport via serve_io
    let msg1 = r#"{"jsonrpc":"2.0","id":10,"method":"ping"}"#;
    let msg2 = r#"{"jsonrpc":"2.0","id":11,"method":"tools/list","params":{}}"#;
    let framed = format!(
        "Content-Length: {}\r\n\r\n{}Content-Length: {}\r\n\r\n{}",
        msg1.len(),
        msg1,
        msg2.len(),
        msg2
    );
    let mut reader = Cursor::new(framed.into_bytes());
    let mut out = Vec::new();
    serve_io(&mut server, &mut reader, &mut out).unwrap();
    let out_str = String::from_utf8(out).unwrap();
    assert!(out_str.contains("Content-Length:"));
    assert!(out_str.contains("\"id\":10"));
    assert!(out_str.contains("\"id\":11"));
}

#[test]
fn mcp_compose_exec_qa_and_cached_figure_workflows() {
    use plotato_core::{FigureSpec, SeriesSpec, StepMode};
    use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape};

    let mut server = McpServer::new(ServerConfig::default());

    let mut fa = FigureSpec::subplots(1, 1);
    fa.size_in = Some((4.0, 3.0));
    fa.axes_mut(0).unwrap().config.title = Some("Panel A".into());
    fa.axes_mut(0).unwrap().series.push(SeriesSpec::Line {
        x: vec![0.0, 1.0, 2.0],
        y: vec![1.0, 3.0, 2.0],
        color: Color::from_hex("#2563eb").unwrap(),
        linewidth: 1.5,
        linestyle: LineStyle::Solid,
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        marker: MarkerShape::None,
        markersize: 4.0,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        alpha: 1.0,
        label: Some("A".into()),
        zorder: 1,
        step: StepMode::None,
        bounds_override: None,
        exclude_from_bounds: false,
    });
    let spec_a = serde_json::to_value(&fa).unwrap();

    let mut fb = FigureSpec::subplots(1, 1);
    fb.size_in = Some((4.0, 3.0));
    fb.axes_mut(0).unwrap().config.title = Some("Panel B".into());
    fb.axes_mut(0).unwrap().config.ylim = Some((2.0, 6.0));
    fb.axes_mut(0).unwrap().series.push(SeriesSpec::Bar {
        positions: vec![0.0, 1.0, 2.0],
        heights: vec![4.0, 3.0, 5.0],
        bottoms: None,
        width: 0.6,
        horizontal: false,
        color: Color::from_hex("#dc2626").unwrap(),
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        label: Some("B".into()),
        category_labels: None,
        hatch: HatchPattern::None,
        zorder: 1,
    });
    let spec_b = serde_json::to_value(&fb).unwrap();

    let r_a = call_tool(
        &mut server,
        "plotato_render",
        json!({ "spec": spec_a, "format": "svg" }),
    );
    assert!(r_a["result"]["isError"] != true, "render A failed: {r_a}");
    let body_a: serde_json::Value =
        serde_json::from_str(r_a["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let fig_a_id = body_a["figure_id"].as_str().unwrap().to_string();

    let r_b = call_tool(
        &mut server,
        "plotato_render",
        json!({ "spec": spec_b, "format": "svg" }),
    );
    assert!(r_b["result"]["isError"] != true);
    let body_b: serde_json::Value =
        serde_json::from_str(r_b["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let fig_b_id = body_b["figure_id"].as_str().unwrap().to_string();
    assert!(server.cached_figure_count() >= 2);

    // Compose nested hstack/vstack tree with cached figure_ids, empty slot, abc, collect_legends, spacing
    let comp = call_tool(
        &mut server,
        "plotato_compose",
        json!({
            "figures": {
                "hstack": [
                    { "figure_id": fig_a_id },
                    { "vstack": [fig_b_id, { "empty": true }], "ratios": [1.0, 0.5] }
                ],
                "ratios": [1.0, 1.5]
            },
            "suptitle": "Composed Tree",
            "abc": { "style": "a)", "loc": "ul" },
            "collect_legends": "bottom",
            "wspace_pt": 10.0,
            "hspace_pt": 12.0,
            "share_x": "col",
            "format": "svg"
        }),
    );
    assert!(comp["result"]["isError"] != true, "compose failed: {comp}");

    let comp_err = call_tool(
        &mut server,
        "plotato_compose",
        json!({ "figures": [{ "figure_id": "nonexistent_fig_999" }] }),
    );
    assert_eq!(comp_err["result"]["isError"], true);
    let comp_both_err = call_tool(
        &mut server,
        "plotato_compose",
        json!({ "figures": { "hstack": [fig_a_id], "vstack": [fig_b_id] } }),
    );
    assert_eq!(comp_both_err["result"]["isError"], true);

    // plotato_exec: figure_id + patch + format (svg, pdf, tiff) + compose inside exec
    let exec_svg = call_tool(
        &mut server,
        "plotato_exec",
        json!({
            "figure_id": fig_a_id,
            "patch": [
                { "op": "replace", "path": "/suptitle", "value": "Exec Patched" }
            ],
            "format": "svg"
        }),
    );
    assert!(
        exec_svg["result"]["isError"] != true,
        "exec svg failed: {exec_svg}"
    );

    let exec_tiff = call_tool(
        &mut server,
        "plotato_exec",
        json!({
            "compose": {
                "figures": [fig_a_id, fig_b_id],
                "direction": "horizontal",
                "abc": "A."
            },
            "format": "tiff"
        }),
    );
    assert!(
        exec_tiff["result"]["isError"] != true,
        "exec tiff failed: {exec_tiff}"
    );

    let exec_err = call_tool(
        &mut server,
        "plotato_exec",
        json!({ "figure_id": "no_such_figure_id" }),
    );
    assert_eq!(exec_err["result"]["isError"], true);

    // QA on figure with truncated bar axis
    let qa_res = call_tool(
        &mut server,
        "check_figure_qa",
        json!({ "spec": spec_b, "journal": "nature" }),
    );
    assert!(qa_res["result"]["isError"] != true, "qa failed: {qa_res}");
}
