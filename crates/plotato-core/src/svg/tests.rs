use super::*;
use crate::display_list::{CoordSpace, PaintCmd, PathSeg};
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
