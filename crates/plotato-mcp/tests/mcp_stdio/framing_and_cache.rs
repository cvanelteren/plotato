use super::*;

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
    let list_resp = McpServer::new(ServerConfig {
        compact_tools: false,
        ..ServerConfig::default()
    })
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
