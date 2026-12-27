mod figure;
mod legend_text_color;
mod projections;
mod regressions;
mod series;

use plotato_core::AxesProjection;
use plotato_style::Color;

fn geo_proj_default(
    projection: plotato_geo::GeoProjection,
    show_coastlines: bool,
    show_graticules: bool,
    ocean_color: Option<Color>,
    land_color: Option<Color>,
    show_borders: bool,
    show_rivers: bool,
) -> AxesProjection {
    AxesProjection::Geo {
        projection,
        show_coastlines,
        show_graticules,
        ocean_color,
        land_color,
        show_borders,
        show_rivers,
        center_lon: 0.0,
        lonlim: None,
        latlim: None,
        boundinglat: None,
        lon_step: None,
        lat_step: None,
        show_labels: false,
        show_lon_labels: None,
        show_lat_labels: None,
        dms: false,
        show_lakes: false,
        round_boundary: true,
        show_minor_graticules: None,
        coast_color: None,
        border_color: None,
        river_color: None,
        lake_color: None,
        show_innerborders: false,
        innerborders_color: None,
        lon_label_sides: None,
        lat_label_sides: None,
        rotate_labels: false,
        lon_lines: None,
        lat_lines: None,
    }
}

fn assert_valid_svg_xml(svg: &str) {
    let trimmed = svg.trim();
    assert!(trimmed.starts_with("<svg "), "missing <svg opening tag");
    assert!(trimmed.ends_with("</svg>"), "missing </svg> closing tag");
    assert!(!trimmed.contains("NaN"), "SVG contains NaN");
    assert!(!trimmed.contains("inf"), "SVG contains lowercase inf");

    let mut stack: Vec<String> = Vec::new();
    let bytes = trimmed.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let end = trimmed[i..]
                .find('>')
                .map(|off| i + off)
                .expect("unclosed XML tag '<'");
            let tag_inner = trimmed[i + 1..end].trim();
            assert!(!tag_inner.is_empty(), "empty XML tag <>");
            if let Some(closing) = tag_inner.strip_prefix('/') {
                let name = closing.split_whitespace().next().unwrap();
                let popped = stack
                    .pop()
                    .unwrap_or_else(|| panic!("unexpected closing tag </{name}> with empty stack"));
                assert_eq!(
                    popped, name,
                    "mismatched XML tag: expected </{popped}>, got </{name}>"
                );
            } else if !tag_inner.ends_with('/') {
                let name = tag_inner.split_whitespace().next().unwrap();
                stack.push(name.to_string());
            }
            i = end + 1;
        } else {
            i += 1;
        }
    }
    assert!(stack.is_empty(), "unclosed XML tags remain: {stack:?}");
}
