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

fn assert_tool_ok_json(
    resp: &serde_json::Value,
    ctx: &str,
) -> (serde_json::Value, Vec<serde_json::Value>) {
    assert!(
        resp.get("error").is_none(),
        "{ctx}: unexpected JSON-RPC error: {resp}"
    );
    let res = resp
        .get("result")
        .unwrap_or_else(|| panic!("{ctx}: missing result field: {resp}"));
    assert_ne!(
        res.get("isError").and_then(|v| v.as_bool()),
        Some(true),
        "{ctx}: tool returned isError=true: {resp}"
    );
    let content = res
        .get("content")
        .and_then(|v| v.as_array())
        .unwrap_or_else(|| panic!("{ctx}: missing content array: {resp}"));
    assert!(!content.is_empty(), "{ctx}: empty content array");
    assert_eq!(content[0]["type"], "text", "{ctx}: expected text content");
    let text = content[0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("{ctx}: missing text payload"));
    let parsed = serde_json::from_str(text)
        .unwrap_or_else(|e| panic!("{ctx}: tool payload is not valid JSON ({e}): {text}"));
    (parsed, content.clone())
}

fn find_svg_in_content<'a>(
    content: &'a [serde_json::Value],
    meta: &'a serde_json::Value,
) -> Option<&'a str> {
    if let Some(s) = meta
        .get("text")
        .or_else(|| meta.get("svg"))
        .and_then(|v| v.as_str())
        .filter(|s| s.starts_with("<svg"))
    {
        return Some(s);
    }
    content
        .iter()
        .skip(1)
        .filter_map(|c| c.get("text").and_then(|v| v.as_str()))
        .find(|s| s.starts_with("<svg"))
}

fn assert_tool_is_error(resp: &serde_json::Value, ctx: &str) {
    assert!(
        resp.get("error").is_none(),
        "{ctx}: expected tool error, got RPC error: {resp}"
    );
    assert_eq!(
        resp["result"]["isError"].as_bool(),
        Some(true),
        "{ctx}: expected isError=true: {resp}"
    );
    let text = resp["result"]["content"][0]["text"].as_str().unwrap_or("");
    let parsed: serde_json::Value = serde_json::from_str(text).expect("error payload must be JSON");
    assert!(
        parsed
            .get("error")
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.is_empty())
    );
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
        json!({ "spec": spec_a, "format": "svg", "return_content": true }),
    );
    let (body_a, content_a) = assert_tool_ok_json(&r_a, "render A");
    assert_eq!(body_a["ok"], json!(true));
    let fig_a_id = body_a["figure_id"].as_str().unwrap().to_string();
    let svg_a = find_svg_in_content(&content_a, &body_a).expect("render A must include SVG");
    assert!(svg_a.contains("Panel A") && svg_a.contains("<path"));

    let r_b = call_tool(
        &mut server,
        "plotato_render",
        json!({ "spec": spec_b, "format": "svg", "return_content": true }),
    );
    let (body_b, content_b) = assert_tool_ok_json(&r_b, "render B");
    assert_eq!(body_b["ok"], json!(true));
    let fig_b_id = body_b["figure_id"].as_str().unwrap().to_string();
    let svg_b = find_svg_in_content(&content_b, &body_b).expect("render B must include SVG");
    assert!(svg_b.contains("Panel B") && svg_b.contains("<rect"));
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
            "format": "svg",
            "return_content": true
        }),
    );
    let (comp_body, comp_content) = assert_tool_ok_json(&comp, "compose");
    assert_eq!(comp_body["ok"], json!(true));
    let comp_svg =
        find_svg_in_content(&comp_content, &comp_body).expect("compose must include SVG");
    assert!(comp_svg.contains("Composed Tree") && comp_svg.contains("<path"));

    let comp_err = call_tool(
        &mut server,
        "plotato_compose",
        json!({ "figures": [{ "figure_id": "nonexistent_fig_999" }] }),
    );
    assert_tool_is_error(&comp_err, "compose missing figure_id");
    let comp_both_err = call_tool(
        &mut server,
        "plotato_compose",
        json!({ "figures": { "hstack": [fig_a_id], "vstack": [fig_b_id] } }),
    );
    assert_tool_is_error(&comp_both_err, "compose both hstack and vstack");

    // plotato_exec: figure_id + patch + format (svg, tiff) + compose inside exec
    let exec_svg = call_tool(
        &mut server,
        "plotato_exec",
        json!({
            "figure_id": fig_a_id,
            "patch": [
                { "op": "replace", "path": "/suptitle", "value": "Exec Patched" }
            ],
            "format": "svg",
            "return_content": true
        }),
    );
    let (exec_svg_body, exec_svg_content) = assert_tool_ok_json(&exec_svg, "exec svg");
    assert_eq!(exec_svg_body["ok"], json!(true));
    let patched_svg =
        find_svg_in_content(&exec_svg_content, &exec_svg_body).expect("exec svg must include SVG");
    assert!(patched_svg.contains("Exec Patched") && patched_svg.contains("<path"));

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
    let (exec_tiff_body, _) = assert_tool_ok_json(&exec_tiff, "exec tiff");
    assert_eq!(exec_tiff_body["ok"], json!(true));
    assert_eq!(exec_tiff_body["format"], json!("tiff"));
    assert!(exec_tiff_body["bytes"].as_u64().is_some_and(|n| n > 200));

    let exec_err = call_tool(
        &mut server,
        "plotato_exec",
        json!({ "figure_id": "no_such_figure_id" }),
    );
    assert_tool_is_error(&exec_err, "exec unknown figure_id");

    // QA on figure with truncated bar axis
    let qa_res = call_tool(
        &mut server,
        "check_figure_qa",
        json!({ "spec": spec_b, "journal": "nature" }),
    );
    let (qa_body, _) = assert_tool_ok_json(&qa_res, "qa");
    assert!(
        qa_body
            .get("findings")
            .and_then(|v| v.as_array())
            .is_some_and(|f| !f.is_empty()),
        "QA on truncated bar axis must report findings: {qa_body}"
    );
}
