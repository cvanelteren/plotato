use super::*;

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
    // Default mode advertises only the 3 compact tools; legacy tools remain callable below.
    let tools = listed["result"]["tools"].as_array().unwrap();
    let tool_names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert_eq!(
        tool_names,
        vec!["plotato_schema", "plotato_exec", "plotato_inspect"]
    );

    // `--all-tools` (compact_tools = false) still advertises all 10 tools in order.
    let mut legacy = McpServer::new(ServerConfig {
        compact_tools: false,
        ..ServerConfig::default()
    });
    let legacy_list = legacy
        .handle_request(&json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}))
        .unwrap();
    let legacy_tools = legacy_list["result"]["tools"].as_array().unwrap();
    assert_eq!(legacy_tools.len(), 10);
    let legacy_names: Vec<&str> = legacy_tools
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        legacy_names,
        vec![
            "plotato_schema",
            "plotato_exec",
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
