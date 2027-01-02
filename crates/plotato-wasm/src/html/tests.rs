use super::payload::{MAX_LINE_3D_POINTS, MAX_MESH_3D_TRIS};
use super::svg_annotate::{find_clip_open_in, write_scoped_svg_fragment};
use super::template::INTERACTIVE_JS;
use super::*;
use plotato_core::{AxesProjection, Camera3D, FormatterSpec, ScaleKind, SeriesSpec, Side};

#[test]
fn write_scoped_svg_fragment_rewrites_ids_and_refs_without_touching_text_or_labels() {
    let input = concat!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\">",
        "<defs>",
        "<clipPath id=\"clip-ax-0\"><rect x=\"0\" y=\"0\" width=\"10\" height=\"10\"/></clipPath>",
        "<linearGradient id=\"cb-grad-0\"></linearGradient>",
        "<pattern id=\"hatch-slash-1\"></pattern>",
        "<radialGradient id=\"clip-ax-0-globe-ocean\"></radialGradient>",
        "</defs>",
        "<g clip-path=\"url(#clip-ax-0)\" data-mp-label=\"check url(#clip-ax-0)\">",
        "<rect fill=\"url(#cb-grad-0)\" stroke=\"url(#hatch-slash-1)\"/>",
        "<use href=\"#sym-a\" xlink:href=\"#sym-b\"/>",
        "<text x=\"1\" y=\"2\">id=\"clip-ax-0\" url(#cb-grad-0)</text>",
        "</g></svg>"
    );
    let mut out = String::new();
    write_scoped_svg_fragment(&mut out, input, "u42");

    assert!(out.contains("id=\"u42-clip-ax-0\""));
    assert!(out.contains("id=\"u42-cb-grad-0\""));
    assert!(out.contains("id=\"u42-hatch-slash-1\""));
    assert!(out.contains("id=\"u42-clip-ax-0-globe-ocean\""));
    assert!(out.contains("clip-path=\"url(#u42-clip-ax-0)\""));
    assert!(out.contains("fill=\"url(#u42-cb-grad-0)\""));
    assert!(out.contains("stroke=\"url(#u42-hatch-slash-1)\""));
    assert!(out.contains("href=\"#u42-sym-a\""));
    assert!(out.contains("xlink:href=\"#u42-sym-b\""));
    // Label attribute and text node must remain untouched
    assert!(out.contains("data-mp-label=\"check url(#clip-ax-0)\""));
    assert!(out.contains("<text x=\"1\" y=\"2\">id=\"clip-ax-0\" url(#cb-grad-0)</text>"));

    // Idempotent if already scoped
    let mut out2 = String::new();
    write_scoped_svg_fragment(&mut out2, &out, "u42");
    assert_eq!(out, out2);
}

#[test]
fn find_clip_open_in_respects_limit_and_never_bleeds_into_later_axes() {
    let synthetic = concat!(
        "<rect x=\"10.00\" y=\"10.00\" width=\"50.00\" height=\"50.00\" fill=\"#fff\"/>\n",
        "<!-- axes 0 intentionally missing its clip group -->\n",
        "<rect x=\"80.00\" y=\"10.00\" width=\"50.00\" height=\"50.00\" fill=\"#fff\"/>\n",
        "<g clip-path=\"url(#clip-ax-1)\">\n<path d=\"M0,0\"/>\n</g>\n",
    );
    let ax1_pos = synthetic.find("x=\"80.00\"").unwrap();
    // Searching axes 0 bounded to `0..ax1_pos` must return None
    assert!(find_clip_open_in(synthetic, 0, ax1_pos, "clip-ax-0", 0).is_none());
    // Even with an unbounded limit, clip-ax-1 must never be matched as clip-ax-0
    assert!(find_clip_open_in(synthetic, 0, synthetic.len(), "clip-ax-0", 0).is_none());
    // Searching axes 1 finds clip-ax-1 cleanly
    assert!(find_clip_open_in(synthetic, ax1_pos, synthetic.len(), "clip-ax-1", 1).is_some());
}

fn extract_embedded_json(html: &str) -> serde_json::Value {
    let marker = "<script type=\"application/json\"";
    let start = html.find(marker).expect("missing application/json script");
    let gt = html[start..].find('>').expect("unclosed script tag") + start + 1;
    let end = html[gt..]
        .find("</script>")
        .expect("missing closing </script>")
        + gt;
    serde_json::from_str(&html[gt..end]).expect("valid embedded interaction JSON")
}

fn collect_dom_and_svg_ids(html: &str) -> Vec<String> {
    let mut ids = Vec::new();
    let bytes = html.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            if html[i..].starts_with("<style")
                && let Some(end) = html[i..].find("</style>")
            {
                i += end + "</style>".len();
                continue;
            }
            if html[i..].starts_with("<script")
                && let Some(gt) = html[i..].find('>')
            {
                let tag = &html[i..i + gt];
                if let Some(id_pos) = tag.find(" id=\"") {
                    let rest = &tag[id_pos + 5..];
                    if let Some(q) = rest.find('"') {
                        ids.push(rest[..q].to_string());
                    }
                }
                if let Some(end) = html[i + gt..].find("</script>") {
                    i += gt + end + "</script>".len();
                    continue;
                }
            }
            if let Some(gt) = html[i..].find('>') {
                let tag = &html[i..i + gt];
                let mut search = tag;
                while let Some(id_pos) = search.find(" id=\"") {
                    let rest = &search[id_pos + 5..];
                    if let Some(q) = rest.find('"') {
                        ids.push(rest[..q].to_string());
                        search = &rest[q + 1..];
                    } else {
                        break;
                    }
                }
                i += gt + 1;
                continue;
            }
        }
        i += 1;
    }
    ids
}

#[test]
fn live_tick_js_helpers_emitted_in_interactive_and_embed_html() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(
        0,
        vec![0.0, 1.0, 2.0, 3.0],
        vec![1.0, 4.0, 2.0, 5.0],
        Some("Series A"),
    )
    .unwrap();
    fig.axes[0].config.grid_x = Some(true);
    fig.axes[0].config.grid_y = Some(true);

    let interactive = render_interactive_html_impl(&fig).expect("interactive html");
    let embed = render_embed_html_impl(&fig).expect("embed html");

    for (label, html) in [("interactive", &interactive), ("embed", &embed)] {
        for helper in [
            "function niceStep(",
            "function fmtNum(",
            "function computeNiceTicks(",
            "function computeDateTicks(",
            "function formatStrftime(",
            "function updateDynamicTicks(",
        ] {
            assert!(
                html.contains(helper),
                "{label} HTML missing live tick JS helper `{helper}`"
            );
        }
        assert!(
            html.contains("data-mp-static-ticks-x=\"0\""),
            "{label} HTML missing static X ticks wrapper"
        );
        assert!(
            html.contains("data-mp-static-ticks-y=\"0\""),
            "{label} HTML missing static Y ticks wrapper"
        );
        assert!(
            html.contains("class=\"mp-dyn-ticks\" data-mp-dyn-ax=\"0\""),
            "{label} HTML missing dynamic ticks SVG overlay group"
        );
        assert!(
            html.contains("data-mp-static-grid=\"0\""),
            "{label} HTML missing static grid wrapper"
        );
        assert!(
            html.contains("class=\"mp-dyn-grid\" data-mp-dyn-grid=\"0\""),
            "{label} HTML missing dynamic grid SVG overlay group"
        );
    }
}

#[test]
fn datetime_axis_metadata_serialized_in_embed_json() {
    let mut fig = FigureSpec::subplots(1, 1);
    let t0 = 1_704_067_200.0; // 2024-01-01 00:00:00 UTC
    fig.add_line(
        0,
        vec![t0, t0 + 86400.0, t0 + 2.0 * 86400.0, t0 + 3.0 * 86400.0],
        vec![10.0, 12.5, 11.0, 14.0],
        Some("Temperature"),
    )
    .unwrap();
    let ax = fig.axes_mut(0).unwrap();
    ax.config.xscale = ScaleKind::DateTime;
    ax.config.x_formatter = Some(FormatterSpec::DateTime {
        format: Some("%b %d %H:%M".to_string()),
        tz_offset_secs: 3600,
    });
    ax.config.x_tick_loc = Some(Side::Top);
    ax.config.y_tick_loc = Some(Side::Right);
    ax.config.x_color = Some(Color::from_hex("#1F4E79").unwrap());
    ax.config.tick_label_size_x = Some(9.5);

    let embed = render_embed_html_impl(&fig).expect("datetime embed html");
    let payload = extract_embedded_json(&embed);
    let ax0 = &payload["axes"][0];

    assert_eq!(ax0["xscale"]["kind"], "datetime");
    assert_eq!(ax0["yscale"]["kind"], "linear");
    assert_eq!(ax0["x_date_fmt"], "%b %d %H:%M");
    assert_eq!(ax0["x_tz_offset"], 3600);
    assert_eq!(ax0["y_tz_offset"], 0);
    assert!(ax0["y_date_fmt"].is_null());
    assert_eq!(ax0["x_tick_color"], "#1f4e79");
    assert_eq!(ax0["x_tick_font_size"], 9.5);
    assert!(
        !ax0["x_tick_font_family"]
            .as_str()
            .unwrap_or_default()
            .is_empty()
    );
    assert_eq!(ax0["x_tick_side"], "top");
    assert_eq!(ax0["y_tick_side"], "right");
    assert_eq!(ax0["show_x_ticklabels"], true);
    assert_eq!(ax0["show_y_ticklabels"], true);
    assert_eq!(ax0["dynamic_ticks"], true);
    assert!(ax0["tick_geom"].is_object());
}

#[test]
fn dual_render_embed_html_has_zero_duplicate_ids_with_dynamic_ticks() {
    use std::collections::HashSet;

    let mut fig1 = FigureSpec::subplots(1, 1);
    let t0 = 1_704_067_200.0;
    fig1.add_line(
        0,
        vec![t0, t0 + 3600.0, t0 + 7200.0],
        vec![1.0, 10.0, 100.0],
        Some("LogDate"),
    )
    .unwrap();
    fig1.axes[0].config.xscale = ScaleKind::DateTime;
    fig1.axes[0].config.yscale = ScaleKind::Log { base: 10.0 };
    fig1.axes[0].config.grid_x = Some(true);
    fig1.axes[0].config.grid_y = Some(true);

    let mut fig2 = FigureSpec::subplots(1, 2);
    fig2.add_line(0, vec![0.0, 5.0, 10.0], vec![2.0, 4.0, 3.0], Some("A"))
        .unwrap();
    fig2.add_line(1, vec![0.0, 5.0, 10.0], vec![1.0, 3.0, 5.0], Some("B"))
        .unwrap();
    fig2.axes[0].config.grid_x = Some(true);
    fig2.axes[1].config.grid_y = Some(true);

    let embed1 = render_embed_html_impl(&fig1).expect("first embed");
    let embed2 = render_embed_html_impl(&fig2).expect("second embed");
    let combined = format!("{embed1}\n{embed2}");

    assert!(!combined.contains("id=\"clip-ax-"));
    assert!(!combined.contains("url(#clip-ax-"));

    let ids = collect_dom_and_svg_ids(&combined);
    assert!(ids.len() >= 6, "expected multiple scoped IDs, got {ids:?}");
    let mut seen = HashSet::new();
    for id in &ids {
        assert!(
            seen.insert(id.as_str()),
            "duplicate DOM/SVG id `{id}` collided across dual render_embed_html() embeds"
        );
    }

    // Verify each embed invokes window.__plotatoInitEmbed with its own unique quoted embed ID
    let uid1 = extract_embedded_json(&embed1)["container_id"]
        .as_str()
        .expect("uid1")
        .to_string();
    let uid2 = extract_embedded_json(&embed2)["container_id"]
        .as_str()
        .expect("uid2")
        .to_string();
    assert_ne!(uid1, uid2, "dual embeds must get distinct container IDs");
    assert!(embed1.contains(&format!(
        "window.__plotatoInitEmbed(\"plotato-embed-{uid1}\");"
    )));
    assert!(embed2.contains(&format!(
        "window.__plotatoInitEmbed(\"plotato-embed-{uid2}\");"
    )));
}

#[test]
fn embed_html_includes_touch_controls_multitouch_pinch_and_iife_invocation() {
    let mut fig2d = FigureSpec::subplots(1, 1);
    fig2d
        .add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 3.0, 2.0], Some("Wave"))
        .unwrap();
    let embed2d = render_embed_html_impl(&fig2d).expect("2D embed html");

    let mut fig3d = FigureSpec::subplots(1, 1);
    fig3d.axes[0].projection = AxesProjection::ThreeD(Camera3D::default());
    let embed3d = render_embed_html_impl(&fig3d).expect("3D embed html");

    assert!(
        INTERACTIVE_JS.trim_start().starts_with(
            "window.__plotatoInitEmbed = window.__plotatoInitEmbed || function (rootId) {"
        ),
        "INTERACTIVE_JS must define idempotent window.__plotatoInitEmbed"
    );
    assert!(
        INTERACTIVE_JS.contains("window.__plotatoEmbedQueue"),
        "INTERACTIVE_JS must drain window.__plotatoEmbedQueue for runtime-last embeds"
    );
    assert!(
        INTERACTIVE_JS.contains("plotatoEmbedInit"),
        "INTERACTIVE_JS must guard against duplicate initialization listeners"
    );

    for (label, html) in [("2D", &embed2d), ("3D", &embed3d)] {
        let uid = extract_embedded_json(html)["container_id"]
            .as_str()
            .expect("container_id")
            .to_string();
        assert!(
            html.contains("<script>\n(function(){if(!window.__plotatoInitEmbed){\n"),
            "{label} embed HTML missing guarded runtime script header"
        );
        assert!(
            html.contains(&format!(
                "window.__plotatoInitEmbed(\"plotato-embed-{uid}\");"
            )),
            "{label} embed HTML missing __plotatoInitEmbed invocation with scoped embed ID"
        );
        for needle in [
            "data-mp-action=\"zoom-in\"",
            "data-mp-action=\"zoom-out\"",
            "pointer: coarse",
            "touch-action: none",
            "pointercancel",
            "active2dPointers",
            "pinch2d",
            "active3dPointers",
            "pinch3d",
            "function inspect2dAt(",
            "function zoomByFactor(",
            "isCoarsePointer",
        ] {
            assert!(
                html.contains(needle),
                "{label} embed HTML missing touch feature `{needle}`"
            );
        }
    }
}

#[test]
fn embed_html_options_include_js_false_and_facecolor_overrides() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 1.5], Some("Line"))
        .unwrap();

    let full = render_embed_html_with_options_impl(&fig, &EmbedHtmlOptions::default())
        .expect("default embed html");
    let slim = render_embed_html_with_options_impl(
        &fig,
        &EmbedHtmlOptions {
            include_js: false,
            facecolor: None,
            ..EmbedHtmlOptions::default()
        },
    )
    .expect("slim embed html");

    assert!(
        full.len() > slim.len() + 40_000,
        "expected include_js=false to save >40KB (full={}, slim={})",
        full.len(),
        slim.len()
    );
    assert!(slim.contains("window.__plotatoInitEmbed(id)"));
    assert!(slim.contains("window.__plotatoEmbedQueue"));
    assert!(!slim.contains("function computeNiceTicks("));
    assert!(embed_runtime_js().contains("window.__plotatoInitEmbed"));

    // facecolor = TRANSPARENT -> CSS `transparent`, never `#000000`
    let transparent = render_embed_html_with_options_impl(
        &fig,
        &EmbedHtmlOptions {
            include_js: false,
            facecolor: Some(Color::TRANSPARENT),
            ..EmbedHtmlOptions::default()
        },
    )
    .expect("transparent embed html");
    assert!(transparent.contains("background: transparent;"));
    assert!(!transparent.contains("background: #000000;"));

    // custom hex facecolor -> appears in CSS
    let custom = render_embed_html_with_options_impl(
        &fig,
        &EmbedHtmlOptions {
            include_js: false,
            facecolor: Some(Color::from_hex("#123456").unwrap()),
            ..EmbedHtmlOptions::default()
        },
    )
    .expect("custom facecolor embed html");
    assert!(custom.contains("background: #123456;"));

    // linked_brush = true emits linked_brush metadata and toolbar controls
    let mut fig_multi = FigureSpec::subplots(1, 2);
    fig_multi
        .add_scatter(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 3.0], Some("A"))
        .unwrap();
    fig_multi
        .add_scatter(1, vec![3.0, 2.0, 1.0], vec![0.5, 1.5, 2.5], Some("B"))
        .unwrap();
    let linked = render_embed_html_with_options_impl(
        &fig_multi,
        &EmbedHtmlOptions {
            include_js: false,
            facecolor: None,
            linked_brush: true,
            ..EmbedHtmlOptions::default()
        },
    )
    .expect("linked brush embed html");
    let linked_payload = extract_embedded_json(&linked);
    assert_eq!(linked_payload["linked_brush"], true);
    assert!(linked.contains("data-mp-action=\"lasso\""));
    assert!(linked.contains("data-mp-action=\"box-select\""));
    assert!(linked.contains("data-mp-action=\"linked-brush\" aria-pressed=\"true\""));
}

#[test]
fn embed_html_3d_scene_payload_hud_events_and_zero_2d_overhead() {
    // 2D-only figure must have zero 3D payload keys or 3D CSS rules
    let mut fig2d = FigureSpec::subplots(1, 1);
    fig2d
        .add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 1.5], Some("2D"))
        .unwrap();
    let html2d = render_embed_html_with_options_impl(
        &fig2d,
        &EmbedHtmlOptions {
            include_js: false,
            facecolor: None,
            ..EmbedHtmlOptions::default()
        },
    )
    .expect("2d embed");
    let payload2d = extract_embedded_json(&html2d);
    let ax2d = payload2d["axes"][0].as_object().expect("axes object");
    assert!(!ax2d.contains_key("z_bounds"));
    assert!(!ax2d.contains_key("camera"));
    assert!(!ax2d.contains_key("ticks_3d"));
    assert!(!ax2d.contains_key("series_3d"));
    assert!(!html2d.contains(".mp-3d-hud"));
    assert!(!html2d.contains(".mp-3d-canvas"));

    // 3D figure emits compact 3D scene payload, HUD CSS, static SVG fallback, and CustomEvents
    let mut fig3d = FigureSpec::subplots(1, 1);
    fig3d.axes[0].projection = AxesProjection::ThreeD(Camera3D {
        elev_deg: 28.0,
        azim_deg: -50.0,
        distance: 2.6,
        fov_deg: 35.0,
        orthographic: false,
    });
    fig3d.axes[0].config.xlabel = Some("X Axis".to_string());
    fig3d.axes[0].config.ylabel = Some("Y Axis".to_string());
    fig3d.axes[0].config.zlabel = Some("Z Axis".to_string());
    fig3d.axes[0].add_series(SeriesSpec::Surface3D {
        x: vec![0.0, 1.0, 2.0],
        y: vec![0.0, 1.0, 2.0],
        z: vec![0.0, 0.5, 1.0, 0.5, 1.0, 0.5, 1.0, 0.5, 0.0],
        nrows: 3,
        ncols: 3,
        colormap: "Viridis".to_string(),
        vmin: None,
        vmax: None,
        wireframe: true,
        alpha: 0.9,
        label: Some("Surf".to_string()),
        vertex_colors: None,
    });
    fig3d.axes[0].add_series(SeriesSpec::Scatter3D {
        x: vec![0.2, 1.0, 1.8],
        y: vec![0.3, 1.1, 1.7],
        z: vec![0.4, 0.9, 0.2],
        sizes: vec![24.0],
        color: Color::from_hex("#d62728").unwrap(),
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        alpha: 1.0,
        label: Some("Pts".to_string()),
    });
    fig3d.axes[0].add_series(SeriesSpec::Line3D {
        x: vec![0.0, 1.0, 2.0],
        y: vec![0.0, 1.0, 2.0],
        z: vec![0.1, 0.8, 0.3],
        color: Color::from_hex("#1f77b4").unwrap(),
        linewidth: 1.5,
        alpha: 1.0,
        label: Some("Curve".to_string()),
        linestyle: plotato_style::LineStyle::Solid,
        dash_pattern: None,
        dash_offset: None,
    });

    let html3d = render_embed_html_impl(&fig3d).expect("3d embed");
    let payload3d = extract_embedded_json(&html3d);
    let ax3d = &payload3d["axes"][0];
    assert_eq!(ax3d["is_3d"], true);
    assert_eq!(ax3d["camera"]["elev_deg"], 28.0);
    assert_eq!(ax3d["camera"]["azim_deg"], -50.0);
    assert_eq!(ax3d["ticks_3d"]["xlabel"], "X Axis");
    assert_eq!(ax3d["ticks_3d"]["ylabel"], "Y Axis");
    assert_eq!(ax3d["ticks_3d"]["zlabel"], "Z Axis");
    let s3d = ax3d["series_3d"].as_array().expect("series_3d array");
    assert_eq!(s3d.len(), 3);
    assert_eq!(s3d[0]["kind"], "surface");
    assert_eq!(s3d[1]["kind"], "scatter");
    assert_eq!(s3d[2]["kind"], "line");
    assert!(html3d.contains(".mp-3d-hud"));
    assert!(html3d.contains("data-mp-3d-svg=\"0\""));
    for ev in [
        "plotato:camera3d",
        "plotato:zoom",
        "plotato:click",
        "plotato:select",
    ] {
        assert!(html3d.contains(ev), "missing CustomEvent {ev} in embed JS");
    }
}

#[test]
fn dense_mesh3d_preserves_area_line3d_preserves_nan_break_and_2d_preserves_source_indices() {
    // 1. Planar 111x111 grid split into 24,200 equal-area triangles
    let nr = 111usize;
    let nc = 111usize;
    let mut verts = Vec::with_capacity(nr * nc);
    for r in 0..nr {
        for c in 0..nc {
            verts.push([
                (c as f64) / ((nc - 1) as f64),
                (r as f64) / ((nr - 1) as f64),
                0.5,
            ]);
        }
    }
    let mut indices = Vec::with_capacity(2 * (nr - 1) * (nc - 1));
    for r in 0..(nr - 1) {
        for c in 0..(nc - 1) {
            let v00 = (r * nc + c) as u32;
            let v01 = (r * nc + c + 1) as u32;
            let v10 = ((r + 1) * nc + c) as u32;
            let v11 = ((r + 1) * nc + c + 1) as u32;
            indices.push([v00, v01, v11]);
            indices.push([v00, v11, v10]);
        }
    }
    let mut fig_mesh = FigureSpec::subplots(1, 1);
    fig_mesh.axes[0].projection = AxesProjection::ThreeD(Camera3D::default());
    fig_mesh.axes[0].add_series(SeriesSpec::Mesh3D {
        vertices: verts,
        indices,
        vertex_colors: None,
        face_color: Color::from_hex("#2b5b84").unwrap(),
        alpha: 1.0,
        label: None,
    });
    let html_mesh = render_embed_html_with_options_impl(
        &fig_mesh,
        &EmbedHtmlOptions {
            include_js: false,
            facecolor: None,
            ..EmbedHtmlOptions::default()
        },
    )
    .expect("dense mesh3d embed");
    let p_mesh = extract_embedded_json(&html_mesh);
    let s_mesh = &p_mesh["axes"][0]["series_3d"][0];
    let out_verts = s_mesh["vertices"].as_array().unwrap();
    let out_tris = s_mesh["tris"].as_array().unwrap();
    assert!(out_tris.len() <= MAX_MESH_3D_TRIS);
    assert!(out_tris.len() >= 8000);
    // Sum projected XY area across all emitted triangles: must cover full [min_x..max_x] x [min_y..max_y] with zero holes
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for v in out_verts {
        let x = v[0].as_f64().unwrap();
        let y = v[1].as_f64().unwrap();
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let mut total_area = 0.0;
    for tr in out_tris {
        let i0 = tr["i"][0].as_u64().unwrap() as usize;
        let i1 = tr["i"][1].as_u64().unwrap() as usize;
        let i2 = tr["i"][2].as_u64().unwrap() as usize;
        let (x0, y0) = (
            out_verts[i0][0].as_f64().unwrap(),
            out_verts[i0][1].as_f64().unwrap(),
        );
        let (x1, y1) = (
            out_verts[i1][0].as_f64().unwrap(),
            out_verts[i1][1].as_f64().unwrap(),
        );
        let (x2, y2) = (
            out_verts[i2][0].as_f64().unwrap(),
            out_verts[i2][1].as_f64().unwrap(),
        );
        total_area += 0.5 * ((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)).abs();
    }
    let bbox_area = (max_x - min_x) * (max_y - min_y);
    assert!(
        (total_area - bbox_area).abs() < 1e-3 * bbox_area,
        "dense mesh lost coverage: area={total_area} vs bbox={bbox_area}"
    );

    // 2. 19,999-point Line3D with y[9999] = NaN must NEVER bridge across the NaN break
    let n_line = 19_999usize;
    let lx: Vec<f64> = (0..n_line)
        .map(|i| (i as f64) / ((n_line - 1) as f64))
        .collect();
    let mut ly: Vec<f64> = (0..n_line)
        .map(|i| if i < 9999 { 0.0 } else { 1.0 })
        .collect();
    ly[9999] = f64::NAN;
    let lz = vec![0.5; n_line];
    let mut fig_line = FigureSpec::subplots(1, 1);
    fig_line.axes[0].projection = AxesProjection::ThreeD(Camera3D::default());
    fig_line.axes[0].add_series(SeriesSpec::Line3D {
        x: lx,
        y: ly,
        z: lz,
        color: Color::from_hex("#d62728").unwrap(),
        linewidth: 1.5,
        alpha: 1.0,
        label: None,
        linestyle: plotato_style::LineStyle::Solid,
        dash_pattern: None,
        dash_offset: None,
    });
    let html_line = render_embed_html_with_options_impl(
        &fig_line,
        &EmbedHtmlOptions {
            include_js: false,
            facecolor: None,
            ..EmbedHtmlOptions::default()
        },
    )
    .expect("dense line3d embed");
    let p_line = extract_embedded_json(&html_line);
    let s_line = &p_line["axes"][0]["series_3d"][0];
    let l_pts = s_line["points"].as_array().unwrap();
    let l_segs = s_line["segments"].as_array().unwrap();
    assert!(l_pts.len() <= MAX_LINE_3D_POINTS);
    // No segment may jump from y ~ -0.5 (first half) to y ~ +0.5 (second half)
    for seg in l_segs {
        let a = seg[0].as_u64().unwrap() as usize;
        let b = seg[1].as_u64().unwrap() as usize;
        let ya = l_pts[a][1].as_f64().unwrap();
        let yb = l_pts[b][1].as_f64().unwrap();
        assert!(
            (ya - yb).abs() < 0.1,
            "Line3D bridged across NaN break: seg [{a}, {b}] jumped y={ya} -> y={yb}"
        );
    }

    // 3. 20,000-point 2D diagonal preserves exact source point_indices (ending at 19999)
    let n2d = 20_000usize;
    let x2d: Vec<f64> = (0..n2d).map(|i| (i as f64) / ((n2d - 1) as f64)).collect();
    let y2d = x2d.clone();
    let mut fig2d = FigureSpec::subplots(1, 1);
    fig2d.add_line(0, x2d, y2d, Some("Diag")).unwrap();
    let html2d = render_embed_html_with_options_impl(
        &fig2d,
        &EmbedHtmlOptions {
            include_js: false,
            facecolor: None,
            ..EmbedHtmlOptions::default()
        },
    )
    .expect("20k 2d embed");
    let p2d = extract_embedded_json(&html2d);
    let s2d = &p2d["axes"][0]["series_2d"][0];
    let p_idxs = s2d["point_indices"]
        .as_array()
        .expect("point_indices present");
    assert_eq!(p_idxs.first().unwrap().as_u64().unwrap(), 0);
    assert_eq!(p_idxs.last().unwrap().as_u64().unwrap(), 19_999);
    assert_eq!(s2d["total_points"].as_u64().unwrap(), 20_000);
}

#[test]
fn scatter_source_len_and_indices_preserved_for_linked_brushing() {
    let mut fig = FigureSpec::subplots(1, 2);
    fig.axes[0].add_series(SeriesSpec::Scatter {
        x: vec![3.0, 7.0, 7.0],
        y: vec![3.0, 3.0, 7.0],
        sizes: vec![25.0],
        color: Color::rgb(0.2, 0.4, 0.8),
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: plotato_style::MarkerShape::Circle,
        edgecolor: None,
        edgewidth: 0.5,
        alpha: 1.0,
        label: Some("filtered".into()),
        zorder: 0,
        source_len: Some(4),
        source_indices: Some(vec![0, 2, 3]),
    });
    fig.axes[1].add_series(SeriesSpec::Scatter {
        x: vec![1.0, 2.0, 3.0, 4.0],
        y: vec![2.0, 3.0, 4.0, 5.0],
        sizes: vec![25.0],
        color: Color::rgb(0.8, 0.2, 0.2),
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: plotato_style::MarkerShape::Circle,
        edgecolor: None,
        edgewidth: 0.5,
        alpha: 1.0,
        label: Some("plain".into()),
        zorder: 0,
        source_len: None,
        source_indices: None,
    });

    let html = render_embed_html_with_options_impl(
        &fig,
        &EmbedHtmlOptions {
            include_js: false,
            linked_brush: true,
            ..EmbedHtmlOptions::default()
        },
    )
    .expect("scatter embed");
    let payload = extract_embedded_json(&html);
    let s0 = &payload["axes"][0]["series_2d"][0];
    assert_eq!(s0["orig_len"].as_u64(), Some(4));
    let idxs0: Vec<u64> = s0["point_indices"]
        .as_array()
        .expect("point_indices present")
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert_eq!(idxs0, vec![0, 2, 3]);

    let s1 = &payload["axes"][1]["series_2d"][0];
    assert!(s1.get("orig_len").is_none());
    assert!(s1.get("point_indices").is_none());
}

fn adaptive_test_figure() -> FigureSpec {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 1.5], Some("Line"))
        .unwrap();
    fig.suptitle = Some("Adaptive Suptitle".into());
    let ax = fig.axes_mut(0).unwrap();
    ax.config.title = Some("Outer Title".into());
    ax.config.xlabel = Some("Time".into());
    ax.config.ylabel = Some("Value".into());
    fig
}

fn svg_part(html: &str) -> &str {
    let start = html.find("<svg").expect("svg start");
    let end = html[start..].find("</svg>").expect("svg end") + start;
    &html[start..end]
}

#[test]
fn adaptive_embed_default_is_transparent_and_tags_outer_chrome() {
    let fig = adaptive_test_figure();
    let html = render_embed_html_with_options_impl(&fig, &EmbedHtmlOptions::default())
        .expect("adaptive embed");
    assert!(html.contains("data-adaptive=\"1\""));
    assert!(html.contains("data-plotato-theme=\"auto\""));
    assert!(html.contains("background: transparent;"));
    assert!(html.contains("color: inherit;"));
    assert!(html.contains("prefers-color-scheme: dark"));
    assert!(html.contains("[data-jp-theme-light=\"false\"]"));
    assert!(html.contains("[data-plotato-host-theme=\"dark\"]"));
    assert!(html.contains(".plt-chrome-text"));
    let svg = svg_part(&html);
    // No opaque full-figure background rect.
    assert!(
        !svg.contains("<rect x=\"0.00\" y=\"0.00\""),
        "adaptive embed must not paint a figure background rect"
    );
    assert!(svg.contains("class=\"plt-chrome-text\""));
    assert!(svg.contains("class=\"plt-chrome-stroke\""));
    // Presentation attributes are preserved so exports without CSS keep their ink.
    assert!(svg.contains("fill=\"#000000\""));
    let payload = extract_embedded_json(&html);
    assert_eq!(payload["adaptive_theme"], true);
    assert_eq!(payload["figure_facecolor"], "#ffffff");
    assert_eq!(payload["axes"][0]["adaptive_x_labels"], true);
    assert_eq!(payload["axes"][0]["adaptive_y_ticks"], true);
}

#[test]
fn adaptive_embed_respects_explicit_overrides() {
    let fig = adaptive_test_figure();
    // Explicit facecolor option.
    let white = render_embed_html_with_options_impl(
        &fig,
        &EmbedHtmlOptions {
            facecolor: Some(Color::WHITE),
            ..EmbedHtmlOptions::default()
        },
    )
    .unwrap();
    assert!(!white.contains("data-adaptive=\"1\""));
    assert!(!svg_part(&white).contains("plt-chrome-"));
    assert!(white.contains("background: #ffffff;"));
    assert!(svg_part(&white).contains("<rect x=\"0.00\" y=\"0.00\""));

    // adaptive_theme = false
    let off = render_embed_html_with_options_impl(
        &fig,
        &EmbedHtmlOptions {
            adaptive_theme: false,
            ..EmbedHtmlOptions::default()
        },
    )
    .unwrap();
    assert!(!off.contains("data-adaptive=\"1\""));
    assert!(!svg_part(&off).contains("plt-chrome-"));

    // Explicit figure facecolor override on the spec.
    let mut tinted = adaptive_test_figure();
    tinted.theme_override = Some(plotato_core::ThemeOverride {
        figure_facecolor: Some(Color::WHITE),
        ..Default::default()
    });
    let html = render_embed_html_with_options_impl(&tinted, &EmbedHtmlOptions::default()).unwrap();
    assert!(!html.contains("data-adaptive=\"1\""));
    assert!(svg_part(&html).contains("<rect x=\"0.00\" y=\"0.00\""));

    // Tinted theme background (non-white) is respected.
    let mut warm = adaptive_test_figure();
    warm.theme.figure_facecolor = Color::from_hex("#faf4ec").unwrap();
    let html = render_embed_html_with_options_impl(&warm, &EmbedHtmlOptions::default()).unwrap();
    assert!(!html.contains("data-adaptive=\"1\""));
    assert!(svg_part(&html).contains("fill=\"#faf4ec\""));

    // Dark theme kept as-is.
    let mut dark = adaptive_test_figure();
    dark.theme.axes_facecolor = Color::from_hex("#121418").unwrap();
    let html = render_embed_html_with_options_impl(&dark, &EmbedHtmlOptions::default()).unwrap();
    assert!(!html.contains("data-adaptive=\"1\""));
    assert!(html.contains("data-plotato-theme=\"dark\""));
}

#[test]
fn adaptive_embed_never_tags_explicit_colors_or_inner_text() {
    let mut fig = adaptive_test_figure();
    fig.axes_mut(0).unwrap().config.y_color = Some(Color::from_hex("#dc143c").unwrap());
    fig.axes_mut(0)
        .unwrap()
        .add_annotation(plotato_core::AnnotationSpec {
            text: "inner note".into(),
            x: 0.5,
            y: 0.5,
            color: None,
            font_size: None,
            align: plotato_style::TextAlign::Center,
            valign: Default::default(),
            font_weight: Default::default(),
            linespacing: None,
            in_axes_fraction: true,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: None,
            bbox_pad: 0.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
            italic: false,
            clip_on: None,
            font_family: None,
        });
    let html = render_embed_html_with_options_impl(&fig, &EmbedHtmlOptions::default()).unwrap();
    let svg = svg_part(&html);
    for el in svg.split('<').filter(|e| e.contains("#dc143c")) {
        assert!(!el.contains("plt-chrome"), "explicit color tagged: <{el}");
    }
    let note = svg
        .split('<')
        .find(|e| e.starts_with("text") && e.contains(">inner note"))
        .expect("inner annotation text");
    assert!(
        !note.contains("plt-chrome"),
        "inner annotation tagged: <{note}"
    );
}

#[test]
fn standalone_interactive_html_stays_non_adaptive() {
    let fig = adaptive_test_figure();
    let html = render_interactive_html_impl(&fig).unwrap();
    assert!(html.starts_with("<!doctype html>"));
    assert!(!html.contains("data-adaptive=\"1\""));
    assert!(!svg_part(&html).contains("plt-chrome-"));
    assert!(svg_part(&html).contains("<rect x=\"0.00\" y=\"0.00\""));
}

#[test]
fn adaptive_embed_tags_outer_legend_but_not_inner_legend() {
    use plotato_core::{GuideTarget, LegendLocation};
    let legend_text = |loc: LegendLocation| {
        let mut fig = adaptive_test_figure();
        fig.add_legend(GuideTarget::Axes(0), loc, None, Some("Legend"));
        let html = render_embed_html_with_options_impl(&fig, &EmbedHtmlOptions::default()).unwrap();
        let svg = svg_part(&html).to_string();
        svg.split('<')
            .find(|e| e.starts_with("text") && e.contains(">Line"))
            .map(str::to_string)
            .expect("legend label")
    };
    let inner = legend_text(LegendLocation::UpperRight);
    assert!(
        !inner.contains("plt-chrome"),
        "inner legend tagged: <{inner}"
    );
    let outer = legend_text(LegendLocation::OuterRight);
    assert!(
        outer.contains("plt-chrome-text"),
        "outer legend untagged: <{outer}"
    );
}

#[test]
fn zero_controls_emitted_when_interactive_is_none() {
    let fig = adaptive_test_figure();
    assert!(fig.interactive.is_none());
    let html = render_interactive_html_impl(&fig).unwrap();
    assert!(!html.contains("<div class=\"mp-controls\""));
    assert!(!html.contains(".mp-controls"));
    let payload = extract_embedded_json(&html);
    assert!(payload.get("interactive").is_none());
}

#[test]
fn interactive_html_compiles_controls_links_brushes_and_fast_path_a_keyframes() {
    use plotato_core::{
        AxisLinkSpec, BrushMode, ControlBinding, ControlDock, ControlSpec, KeyframeAxesDelta,
        KeyframeEasing, KeyframeSeriesDelta, KeyframeStop, KeyframeTrackSpec, LoopMode,
        PlaybackSpec, SelectionBrushSpec,
    };

    let mut fig = FigureSpec::subplots(1, 2);
    fig.add_line(0, vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 2.0], Some("Wave"))
        .unwrap();
    fig.add_scatter(1, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 1.5], Some("Pts"))
        .unwrap();

    let inter = fig.interactive_mut();
    inter.layout.dock = ControlDock::Bottom;
    inter.keyframes.push(KeyframeTrackSpec {
        id: "wave_track".to_string(),
        easing: KeyframeEasing::CubicInOut,
        lock_bounds: true,
        frames: vec![
            KeyframeStop {
                at: 0.0,
                key: None,
                label: Some("t=0".to_string()),
                series_deltas: vec![KeyframeSeriesDelta {
                    axes_id: 0,
                    series_index: 0,
                    x: None,
                    y: Some(vec![0.0, 1.0, 2.0]),
                    z: None,
                    sizes: None,
                    c_values: None,
                    heights: None,
                    alpha: None,
                }],
                axes_deltas: vec![KeyframeAxesDelta {
                    axes_id: 0,
                    xlim: None,
                    ylim: Some((0.0, 5.0)),
                    title: None,
                    camera: None,
                }],
                patch: Vec::new(),
            },
            KeyframeStop {
                at: 10.0,
                key: None,
                label: Some("t=10".to_string()),
                series_deltas: vec![KeyframeSeriesDelta {
                    axes_id: 0,
                    series_index: 0,
                    x: None,
                    y: Some(vec![2.0, 4.0, 3.0]),
                    z: None,
                    sizes: None,
                    c_values: None,
                    heights: None,
                    alpha: None,
                }],
                axes_deltas: vec![KeyframeAxesDelta {
                    axes_id: 0,
                    xlim: None,
                    ylim: Some((0.0, 6.0)),
                    title: None,
                    camera: None,
                }],
                patch: Vec::new(),
            },
        ],
    });
    inter.controls.push(ControlSpec::Slider {
        id: "t".to_string(),
        label: "Time".to_string(),
        min: 0.0,
        max: 10.0,
        step: 0.5,
        value: 0.0,
        unit: Some("s".to_string()),
        format: Some("{:.1} s".to_string()),
        play: Some(PlaybackSpec {
            fps: 30.0,
            loop_mode: LoopMode::PingPong,
            autoplay: false,
        }),
        bindings: vec![ControlBinding::KeyframeTrack {
            track_id: "wave_track".to_string(),
            interpolate: true,
        }],
        throttle_ms: 33,
        host_callback: false,
    });
    inter.controls.push(ControlSpec::Toggle {
        id: "show_pts".to_string(),
        label: "Show Points".to_string(),
        value: true,
        bindings: vec![ControlBinding::SeriesVisibility {
            axes_id: 1,
            series_indices: vec![0],
            invert: false,
        }],
        host_callback: false,
    });
    inter.axis_links.push(AxisLinkSpec {
        id: "link_x".to_string(),
        axes_ids: vec![0, 1],
        link_x: true,
        link_y: false,
    });
    inter.brushes.push(SelectionBrushSpec {
        id: "brush_main".to_string(),
        axes_ids: vec![0, 1],
        modes: vec![BrushMode::Box, BrushMode::Lasso],
        default_mode: BrushMode::Lasso,
        linked: true,
        unselected_alpha: 0.25,
        highlight_color: None,
        host_callback: false,
    });

    let html = render_interactive_html_impl(&fig).unwrap();
    assert!(html.contains("data-mp-controls=\"1\""));
    assert!(html.contains("data-dock=\"bottom\""));
    assert!(html.contains(".mp-controls"));
    assert!(html.contains("__plotatoInitControls"));
    assert!(html.contains("__plotatoRegisterControl"));

    let payload = extract_embedded_json(&html);
    assert_eq!(payload["linked_brush"], true);
    let inter_json = &payload["interactive"];
    assert_eq!(inter_json["dock"], "bottom");
    assert_eq!(inter_json["controls"].as_array().unwrap().len(), 2);
    assert_eq!(inter_json["axis_links"].as_array().unwrap().len(), 1);
    assert_eq!(inter_json["brush_config"]["default_mode"], "lasso");
    assert_eq!(inter_json["tracks"][0]["kind"], "numeric_delta");
    assert_eq!(inter_json["tracks"][0]["easing"], "cubic_in_out");
    assert_eq!(
        inter_json["tracks"][0]["stops"].as_array().unwrap().len(),
        2
    );
}

#[test]
fn interactive_html_compiles_fast_path_b_svg_snapshots_for_axis_scale_and_cap_guard() {
    use plotato_core::{
        AxisChannel, ControlBinding, ControlSpec, KeyframeSeriesDelta, KeyframeStop,
        KeyframeTrackSpec,
    };

    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![1.0, 2.0, 3.0], vec![1.0, 10.0, 100.0], Some("Exp"))
        .unwrap();

    // Build a track with 150 stops to verify MAX_COMPILED_HTML_STATES = 120 guard.
    let mut frames = Vec::with_capacity(150);
    for i in 0..150 {
        let t = i as f64;
        frames.push(KeyframeStop {
            at: t,
            key: None,
            label: None,
            series_deltas: vec![KeyframeSeriesDelta {
                axes_id: 0,
                series_index: 0,
                x: None,
                y: Some(vec![1.0 + t * 0.01, 10.0 + t * 0.1, 100.0 + t]),
                z: None,
                sizes: None,
                c_values: None,
                heights: None,
                alpha: None,
            }],
            axes_deltas: Vec::new(),
            patch: Vec::new(),
        });
    }

    let inter = fig.interactive_mut();
    inter.keyframes.push(KeyframeTrackSpec {
        id: "dense".to_string(),
        frames,
        easing: plotato_core::KeyframeEasing::Linear,
        lock_bounds: true,
    });
    inter.controls.push(ControlSpec::Slider {
        id: "step".to_string(),
        label: "Step".to_string(),
        min: 0.0,
        max: 149.0,
        step: 1.0,
        value: 0.0,
        unit: None,
        format: None,
        play: None,
        bindings: vec![ControlBinding::KeyframeTrack {
            track_id: "dense".to_string(),
            interpolate: true,
        }],
        throttle_ms: 33,
        host_callback: false,
    });
    inter.controls.push(ControlSpec::Toggle {
        id: "log_y".to_string(),
        label: "Log Y".to_string(),
        value: false,
        bindings: vec![ControlBinding::AxisScale {
            axes_id: 0,
            axis: AxisChannel::Y,
            when_true: ScaleKind::Log { base: 10.0 },
            when_false: ScaleKind::Linear,
        }],
        host_callback: false,
    });

    let html = render_embed_html_impl(&fig).unwrap();
    let payload = extract_embedded_json(&html);
    let inter_json = &payload["interactive"];
    assert!(inter_json["state_cap_warning"].as_str().is_some());

    let tracks = inter_json["tracks"].as_array().unwrap();
    let dense = tracks.iter().find(|t| t["id"] == "dense").unwrap();
    assert_eq!(dense["kind"], "numeric_delta");
    assert!(dense["stops"].as_array().unwrap().len() <= MAX_COMPILED_HTML_STATES);

    let scale_track = tracks
        .iter()
        .find(|t| t["kind"] == "svg_layer_snapshots")
        .expect("AxisScale must compile to svg_layer_snapshots");
    assert_eq!(scale_track["stops"].as_array().unwrap().len(), 2);
    assert_eq!(scale_track["snapshots"].as_array().unwrap().len(), 2);
}

#[test]
fn interactive_html_escapes_script_injection_and_forbids_eval() {
    use plotato_core::{ControlSpec, DropdownOption};

    let mut fig = adaptive_test_figure();
    let inter = fig.interactive_mut();
    inter.controls.push(ControlSpec::Dropdown {
        id: "mode".to_string(),
        label: "Evil </script><script>alert(1)</script>".to_string(),
        options: vec![
            DropdownOption {
                value: "a".to_string(),
                label: "<b>A</b></script>".to_string(),
            },
            DropdownOption {
                value: "b".to_string(),
                label: "B & C".to_string(),
            },
        ],
        selected: "a".to_string(),
        bindings: Vec::new(),
        host_callback: false,
    });

    let html = render_interactive_html_impl(&fig).unwrap();
    let lower = html.to_ascii_lowercase();
    assert_eq!(lower.matches("</script>").count(), 2);
    assert!(!html.contains("<script>alert(1)</script>"));
    assert!(html.contains("\\u003c/script\\u003e"));

    let controls_js = include_str!("../embed_controls.js");
    assert!(!controls_js.contains("eval("));
    assert!(!controls_js.contains("new Function"));
    assert!(
        controls_js.lines().count() <= 500,
        "embed_controls.js exceeded 500 LOC ceiling: {} lines",
        controls_js.lines().count()
    );
    assert!(INTERACTIVE_JS.contains("__plotatoInitControls"));
    assert!(INTERACTIVE_JS.contains("__plotatoRegisterControl"));
}

#[test]
fn streaming_json_script_escape_handles_uppercase_script_and_separators() {
    let raw = "{\"evil\":\"</SCRIPT><Script>a&b\u{2028}c\u{2029}d</script>\"}";
    let escaped = escape_json_for_html_script(raw);
    assert!(!escaped.to_ascii_lowercase().contains("</script>"));
    assert!(escaped.contains("\\u003c/SCRIPT\\u003e"));
    assert!(escaped.contains("\\u0026"));
    assert!(escaped.contains("\\u2028"));
    assert!(escaped.contains("\\u2029"));

    // Verify chunked streaming writer produces identical bytes even with 1-byte chunks
    let mut streamed = String::new();
    let payload = serde_json::json!({
        "upper": "</SCRIPT><SCRIPT>alert(1)</SCRIPT>",
        "sep": "a\u{2028}b\u{2029}c&d",
    });
    write_escaped_json_into(&mut streamed, &payload, 256).expect("streamed escape");
    let expected = escape_json_for_html_script(&serde_json::to_string(&payload).unwrap());
    assert_eq!(streamed, expected);
    assert!(!streamed.to_ascii_lowercase().contains("</script>"));
}
