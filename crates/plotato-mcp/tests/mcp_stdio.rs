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

#[path = "mcp_stdio/framing_and_cache.rs"]
mod framing_and_cache;
#[path = "mcp_stdio/protocol_and_subprocess.rs"]
mod protocol_and_subprocess;
#[path = "mcp_stdio/qa_grammar_and_waves.rs"]
mod qa_grammar_and_waves;
#[path = "mcp_stdio/tools_and_render.rs"]
mod tools_and_render;
#[path = "mcp_stdio/unified_exec_and_compact.rs"]
mod unified_exec_and_compact;
