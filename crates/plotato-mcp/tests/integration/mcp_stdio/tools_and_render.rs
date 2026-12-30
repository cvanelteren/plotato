use super::*;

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
