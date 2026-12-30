use super::*;

#[test]
fn compact_tools_mode_exposes_three_tools_and_exec_workflows() {
    let bin = env!("CARGO_BIN_EXE_plotato-mcp");
    let mut child = Command::new(bin)
        .arg("--compact-tools")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn plotato-mcp --compact-tools");

    let mut child_in = child.stdin.take().unwrap();
    let mut child_out = BufReader::new(child.stdout.take().unwrap());

    let mut send_recv = |req: Value| -> Value {
        writeln!(child_in, "{}", serde_json::to_string(&req).unwrap()).unwrap();
        child_in.flush().unwrap();
        let mut line = String::new();
        let n = child_out.read_line(&mut line).unwrap();
        assert!(n > 0, "unexpected EOF");
        serde_json::from_str(line.trim()).unwrap()
    };

    let init = send_recv(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2025-06-18"}
    }));
    assert!(
        init["result"]["instructions"]
            .as_str()
            .unwrap()
            .contains("Compact 3-tool mode")
    );

    let listed = send_recv(json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list"
    }));
    let names: Vec<&str> = listed["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        vec!["plotato_schema", "plotato_exec", "plotato_inspect"]
    );

    // 1. plotato_schema with lang="python" and lang="rust"
    let py_schema = send_recv(json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "plotato_schema",
            "arguments": {"topic": "layers", "lang": "python"}
        }
    }));
    let py_doc = parse_text_block(&py_schema["result"]);
    assert_eq!(py_doc["topic"], "layers");
    assert_eq!(py_doc["lang"], "python");
    assert_eq!(py_doc["count"], 5);
    assert!(py_doc["idioms"]["3d"].as_str().unwrap().contains("volume"));

    // 2. plotato_exec(spec) -> figure_id, then incremental patch + figure_id!
    let exec1 = send_recv(json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "plotato_exec",
            "arguments": {
                "spec": minimal_spec_json(),
                "fmt": "svg",
                "include_qa": true
            }
        }
    }));
    let doc1 = parse_text_block(&exec1["result"]);
    assert_eq!(doc1["ok"], true);
    assert_eq!(doc1["mode"], "spec");
    assert!(doc1["qa"]["score"].as_u64().is_some());
    let fid1 = doc1["figure_id"].as_str().unwrap().to_string();

    // Patch title in ~15 tokens without resending the full FigureSpec!
    let exec_patch = send_recv(json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {
            "name": "plotato_exec",
            "arguments": {
                "figure_id": &fid1,
                "patch": [{"op": "replace", "path": "/axes/0/config/title", "value": "Patched In 15 Tokens"}],
                "fmt": "svg"
            }
        }
    }));
    let patch_doc = parse_text_block(&exec_patch["result"]);
    assert_eq!(patch_doc["ok"], true);
    assert_eq!(patch_doc["mode"], "patch");
    assert_eq!(patch_doc["parent_figure_id"], fid1);
    assert_eq!(patch_doc["patch_ops"], 1);
    assert!(
        patch_doc["text"]
            .as_str()
            .unwrap()
            .contains("Patched In 15 Tokens")
    );
    let fid2 = patch_doc["figure_id"].as_str().unwrap().to_string();
    assert_ne!(fid2, fid1);

    // 3. plotato_inspect(compact=true)
    let insp = send_recv(json!({
        "jsonrpc": "2.0",
        "id": 6,
        "method": "tools/call",
        "params": {
            "name": "plotato_inspect",
            "arguments": {"figure_id": &fid2, "compact": true}
        }
    }));
    let insp_doc = parse_text_block(&insp["result"]);
    assert_eq!(insp_doc["ok"], true);
    assert!(insp_doc["size_in"].is_array());
    assert!(insp_doc.get("issues").is_none());
    assert_eq!(insp_doc["axes"][0]["title"], "Patched In 15 Tokens");

    drop(child_in);
    assert!(child.wait().unwrap().success());
}

#[test]
fn exec_supports_grammar_display_list_compose_tiff_and_sandboxed_output() {
    let out_dir = make_temp_dir("exec_unified");
    let mut server = McpServer::new(ServerConfig {
        allow_output_dir: Some(out_dir.clone()),
        compact_tools: true,
        ..ServerConfig::default()
    });

    // 1. Grammar + data -> PNG
    let gram_res = call_tool_ok(
        &mut server,
        1,
        "plotato_exec",
        json!({
            "grammar": {
                "aes": {"x": "x", "y": "y"},
                "layers": [{"geom": "line"}],
                "labels": {"title": "Exec Grammar"}
            },
            "data": {"x": [0.0, 1.0, 2.0], "y": [1.0, 3.0, 2.0]},
            "fmt": "svg"
        }),
    );
    let gram_doc = parse_text_block(&gram_res);
    assert_eq!(gram_doc["mode"], "grammar");
    assert!(gram_doc["text"].as_str().unwrap().contains("Exec Grammar"));
    let fid_g = gram_doc["figure_id"].as_str().unwrap().to_string();

    // 2. DisplayList layered onto cached figure_id
    let dl_res = call_tool_ok(
        &mut server,
        2,
        "plotato_exec",
        json!({
            "figure_id": &fid_g,
            "display_list": {
                "commands": [
                    {
                        "Text": {
                            "x": 0.5,
                            "y": 0.5,
                            "text": "DL Overlay",
                            "space": "AxesFraction"
                        }
                    }
                ]
            },
            "display_list_label": "Overlay",
            "fmt": "svg"
        }),
    );
    let dl_doc = parse_text_block(&dl_res);
    assert_eq!(dl_doc["mode"], "display_list");
    assert_eq!(dl_doc["display_list_commands"], 1);
    assert!(dl_doc["text"].as_str().unwrap().contains("DL Overlay"));
    let fid_dl = dl_doc["figure_id"].as_str().unwrap().to_string();

    // 3. Compose cached figure_ids -> TIFF written inside sandbox
    let tiff_path = out_dir.join("plate.tiff");
    let comp_res = call_tool_ok(
        &mut server,
        3,
        "plotato_exec",
        json!({
            "compose": {
                "figures": [&fid_g, &fid_dl],
                "abc": "(a)",
                "suptitle": "Unified Plate"
            },
            "fmt": "tiff",
            "dpi": 96.0,
            "output_path": tiff_path.to_string_lossy()
        }),
    );
    let comp_doc = parse_text_block(&comp_res);
    assert_eq!(comp_doc["mode"], "compose");
    assert_eq!(comp_doc["format"], "tiff");
    assert_eq!(comp_doc["mime_type"], "image/tiff");
    assert!(tiff_path.exists());
    let tiff_bytes = BASE64_STD
        .decode(comp_doc["data_base64"].as_str().unwrap())
        .unwrap();
    // Little-endian TIFF magic header ("II*\0")
    assert_eq!(&tiff_bytes[..4], b"II\x2a\x00");
    assert_eq!(fs::read(&tiff_path).unwrap(), tiff_bytes);

    // 4. Single-object patch convenience + sandbox escape rejection
    let single_patch = parse_text_block(&call_tool_ok(
        &mut server,
        4,
        "plotato_exec",
        json!({
            "figure_id": &fid_g,
            "patch": {"op": "replace", "path": "/axes/0/config/xlabel", "value": "Time ($t$)"},
            "fmt": "svg"
        }),
    ));
    assert_eq!(single_patch["patch_ops"], 1);

    let esc_err = call_tool_err(
        &mut server,
        5,
        "plotato_exec",
        json!({
            "figure_id": &fid_g,
            "fmt": "svg",
            "output_path": "../escape.svg"
        }),
    );
    assert_eq!(esc_err["error_type"], "PermissionError");

    let _ = fs::remove_dir_all(&out_dir);
}
