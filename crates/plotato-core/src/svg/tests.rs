use super::*;
use crate::display_list::{CoordSpace, GroupPivot, PaintCmd, PathSeg};
use plotato_style::Color;

#[test]
fn parses_basic_shapes_and_tints_current_color() {
    let svg = r#"
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <circle cx="12" cy="12" r="6"/>
            <path d="M12 2V4 M12 20V22 M4 12H2"/>
            <rect x="10" y="10" width="4" height="4" rx="1"/>
        </svg>
    "#;
    let tint = Color::from_hex("#C83E2B").expect("valid hex");
    let mut opts = SvgOptions::anchored(0.5, 0.5, SvgAnchorSpace::AxesFraction, 24.0);
    opts.color = Some(tint);
    let dl = compile_svg_to_display_list(svg, &opts).expect("compile svg");
    assert_eq!(dl.commands.len(), 3);
    for cmd in &dl.commands {
        match cmd {
            PaintCmd::Path {
                segments,
                fill,
                stroke,
                space,
                ..
            } => {
                assert!(!segments.is_empty());
                assert!(fill.is_none());
                let st = stroke.as_ref().expect("tinted stroke");
                assert!((st.color.r - tint.r).abs() < 1e-4);
                assert!((st.color.g - tint.g).abs() < 1e-4);
                assert!((st.color.b - tint.b).abs() < 1e-4);
                assert_eq!(
                    *space,
                    CoordSpace::PointsOffsetFromAxesFraction { x: 0.5, y: 0.5 }
                );
            }
            other => panic!("expected PaintCmd::Path, got {other:?}"),
        }
    }
}

#[test]
fn sanitizes_script_external_image_and_event_handlers() {
    let malicious = r##"
        <svg viewBox="0 0 24 24" onload="alert(1)">
            <script>alert('xss')</script>
            <image href="https://evil.example/track.png" width="24" height="24"/>
            <foreignObject width="24" height="24"><body/></foreignObject>
            <use xlink:href="http://evil.example/icon.svg#x"/>
            <circle cx="12" cy="12" r="8" fill="#1E4E79" onclick="steal()"/>
        </svg>
    "##;
    let parsed = parse_and_sanitize_svg(malicious).expect("should sanitize safely");
    assert_eq!(parsed.stripped_elements, 3);
    assert!(parsed.stripped_attrs >= 3);
    let opts = SvgOptions::anchored(1.0, 2.0, SvgAnchorSpace::Data, 16.0);
    let dl = compile_svg_to_display_list(malicious, &opts).expect("compile sanitized svg");
    assert_eq!(dl.commands.len(), 1);
}

#[test]
fn rejects_xxe_doctype_and_excessive_nesting() {
    let xxe = r#"<!DOCTYPE svg [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><svg>&xxe;</svg>"#;
    let err = parse_and_sanitize_svg(xxe).expect_err("XXE must be rejected");
    assert!(err.to_string().contains("DTD/DOCTYPE/ENTITY"));

    let mut deep = String::from("<svg viewBox=\"0 0 10 10\">");
    for _ in 0..70 {
        deep.push_str("<g>");
    }
    deep.push_str("<circle cx=\"5\" cy=\"5\" r=\"2\"/>");
    for _ in 0..70 {
        deep.push_str("</g>");
    }
    deep.push_str("</svg>");
    let err2 = parse_and_sanitize_svg(&deep).expect_err("deep nesting must be rejected");
    assert!(err2.to_string().contains("nesting depth"));
}

#[test]
fn supports_local_use_defs_and_svg_arc_command() {
    let svg = r##"
        <svg viewBox="0 0 24 24">
            <defs>
                <path id="arc" d="M4 12 A8 8 0 0 1 20 12" fill="none" stroke="#1E4E79" stroke-width="2"/>
            </defs>
            <use href="#arc" y="2"/>
        </svg>
    "##;
    let opts = SvgOptions::anchored(0.0, 0.0, SvgAnchorSpace::Data, 24.0);
    let dl = compile_svg_to_display_list(svg, &opts).expect("compile arc + use");
    assert_eq!(dl.commands.len(), 1);
    if let PaintCmd::Path { segments, .. } = &dl.commands[0] {
        assert!(
            segments.iter().any(|s| matches!(s, PathSeg::CubicTo(..))),
            "SVG arc must lower to cubic Bezier segments"
        );
    } else {
        panic!("expected PaintCmd::Path");
    }
}

#[test]
fn explicit_zero_size_viewbox_disables_rendering() {
    let opts = SvgOptions::anchored(0.5, 0.5, SvgAnchorSpace::AxesFraction, 40.0);
    for svg in [
        r#"<svg viewBox="0 0 0 0"><rect width="2" height="1" fill="red"/></svg>"#,
        r#"<svg viewBox="0 0 0 10"><rect width="2" height="1" fill="red"/></svg>"#,
        r#"<svg viewBox="0 0 10 0"><rect width="2" height="1" fill="red"/></svg>"#,
        r#"<svg width="0" height="10"><rect width="2" height="1" fill="red"/></svg>"#,
    ] {
        let dl = compile_svg_to_display_list(svg, &opts).expect("zero viewBox compiles cleanly");
        assert!(
            dl.commands.is_empty(),
            "zero-size viewport must emit empty DisplayList: {svg}"
        );
    }
}

#[test]
fn extent_rotation_emits_display_space_pivot_group() {
    let svg = r#"<svg viewBox="0 0 2 1"><rect width="2" height="1" fill="red"/></svg>"#;
    let opts = SvgOptions {
        placement: SvgPlacement::Extent {
            xmin: 0.2,
            xmax: 0.8,
            ymin: 0.4,
            ymax: 0.6,
            space: CoordSpace::AxesFraction,
            reference_size_pt: 24.0,
        },
        color: None,
        alpha: 1.0,
        rotation_deg: 90.0,
        clip_on: false,
        exclude_from_bounds: true,
    };
    let dl = compile_svg_to_display_list(svg, &opts).expect("compile rotated extent");
    assert_eq!(dl.commands.len(), 1);
    match &dl.commands[0] {
        PaintCmd::Group {
            rotation_deg,
            pivot,
            commands,
            ..
        } => {
            assert!((*rotation_deg - 90.0).abs() < 1e-6);
            match pivot {
                Some(GroupPivot::RectCenter(rect, space)) => {
                    assert_eq!(*space, CoordSpace::AxesFraction);
                    assert!((rect.x - 0.2).abs() < 1e-12);
                    assert!((rect.y - 0.4).abs() < 1e-12);
                    assert!((rect.width - 0.6).abs() < 1e-12);
                    assert!((rect.height - 0.2).abs() < 1e-12);
                }
                other => panic!("expected RectCenter pivot, got {other:?}"),
            }
            assert!(!commands.is_empty());
        }
        other => panic!("expected rotated Group, got {other:?}"),
    }
}

#[test]
fn group_opacity_and_placement_alpha_emit_isolated_groups() {
    let svg = r#"
        <svg viewBox="0 0 10 5">
            <g opacity="0.5" fill="red">
                <rect width="7" height="5"/>
                <rect x="3" width="7" height="5"/>
            </g>
        </svg>
    "#;
    let opts = SvgOptions::anchored(0.5, 0.5, SvgAnchorSpace::AxesFraction, 50.0);
    let dl = compile_svg_to_display_list(svg, &opts).expect("compile opacity group");
    assert_eq!(dl.commands.len(), 1);
    match &dl.commands[0] {
        PaintCmd::Group {
            opacity, commands, ..
        } => {
            assert!((*opacity - 0.5).abs() < 1e-4);
            assert_eq!(commands.len(), 2);
            for cmd in commands {
                if let PaintCmd::Path { fill, .. } = cmd {
                    let f = fill.as_ref().expect("child fill");
                    assert!(
                        (f.alpha - 1.0).abs() < 1e-4,
                        "group opacity must not be baked into child fill alpha"
                    );
                }
            }
        }
        other => panic!("expected opacity Group, got {other:?}"),
    }

    let mut alpha_opts = SvgOptions::anchored(0.5, 0.5, SvgAnchorSpace::AxesFraction, 50.0);
    alpha_opts.alpha = 0.5;
    let opaque_svg = r#"<svg viewBox="0 0 10 5"><g fill="red"><rect width="7" height="5"/><rect x="3" width="7" height="5"/></g></svg>"#;
    let dl2 =
        compile_svg_to_display_list(opaque_svg, &alpha_opts).expect("compile placement alpha");
    assert_eq!(dl2.commands.len(), 1);
    match &dl2.commands[0] {
        PaintCmd::Group {
            opacity, commands, ..
        } => {
            assert!((*opacity - 0.5).abs() < 1e-4);
            assert_eq!(commands.len(), 2);
        }
        other => panic!("expected placement-alpha Group, got {other:?}"),
    }
}

#[test]
fn sanitizes_file_urls_css_urls_and_billion_laughs() {
    let probe = r##"
        <svg viewBox="0 0 10 10">
            <image href="file:///etc/passwd" width="10" height="10"/>
            <use href="file:///etc/passwd#x"/>
            <rect width="10" height="10" style="fill:url(https://evil.example/a.svg#g)"/>
            <rect width="10" height="10" style="fill:url(data:image/svg+xml;base64,PHN2Zz4=)"/>
        </svg>
    "##;
    let parsed = parse_and_sanitize_svg(probe).expect("sanitizes unsafe URLs");
    assert!(parsed.stripped_elements >= 1);
    assert!(parsed.stripped_attrs >= 3);

    let billion_laughs = concat!(
        r#"<?xml version="1.0"?>"#,
        r#"<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>"#,
        r#"<svg viewBox="0 0 10 10"><rect width="10" height="10" fill="red"/></svg>"#,
    );
    assert!(parse_and_sanitize_svg(billion_laughs).is_err());
}

#[test]
fn shape_level_opacity_with_fill_and_stroke_emits_isolated_group() {
    let shape_svg = r#"
        <svg viewBox="0 0 10 5">
            <rect opacity="0.5" x="2" y="1" width="6" height="3"
                  fill="red" stroke="blue" stroke-width="1"
                  fill-opacity="0.6" stroke-opacity="0.8"/>
        </svg>
    "#;
    let group_svg = r#"
        <svg viewBox="0 0 10 5">
            <g opacity="0.5">
                <rect x="2" y="1" width="6" height="3"
                      fill="red" stroke="blue" stroke-width="1"
                      fill-opacity="0.6" stroke-opacity="0.8"/>
            </g>
        </svg>
    "#;
    let opts = SvgOptions::anchored(0.5, 0.5, SvgAnchorSpace::AxesFraction, 100.0);
    let dl_shape = compile_svg_to_display_list(shape_svg, &opts).expect("compile shape opacity");
    let dl_group = compile_svg_to_display_list(group_svg, &opts).expect("compile group opacity");
    assert_eq!(dl_shape.commands, dl_group.commands);
}
