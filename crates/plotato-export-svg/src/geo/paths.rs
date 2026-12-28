use crate::util::{DataMapper2D, push_opacity_attr, push_svg_cmd_xy};
use plotato_geo::GeoProjection;
use plotato_geo::geo_marks::{project_geo_feature_lines, project_geo_polygon};
use plotato_style::fmt_fast::{push_fixed2, push_svg_rgb};
use plotato_style::{Color, HatchPattern};
use std::collections::HashSet;
use std::fmt::Write as _;

pub(super) fn build_closed_path(pts: &[[f64; 2]], mapper: &DataMapper2D<'_>) -> String {
    let mut d = String::with_capacity(pts.len() * 16);
    let mut started = false;
    for &[px, py] in pts {
        if let Some((sx, sy)) = mapper.map_point(px, py) {
            if !started {
                push_svg_cmd_xy(&mut d, "M ", sx, sy);
                started = true;
            } else {
                push_svg_cmd_xy(&mut d, " L ", sx, sy);
            }
        }
    }
    if started {
        d.push_str(" Z");
    }
    d
}

pub(super) fn append_mapped_polyline(
    out: &mut String,
    pts: &[[f64; 2]],
    mapper: &DataMapper2D<'_>,
) {
    out.reserve(pts.len() * 16);
    let mut started = false;
    for &[px, py] in pts {
        if let Some((sx, sy)) = mapper.map_point(px, py) {
            if !started {
                if !out.is_empty() {
                    out.push(' ');
                }
                push_svg_cmd_xy(out, "M ", sx, sy);
                started = true;
            } else {
                push_svg_cmd_xy(out, " L ", sx, sy);
            }
        } else {
            started = false;
        }
    }
}

pub(super) fn append_land_polygon_path(
    out: &mut String,
    poly: &[(f64, f64)],
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    let projected = project_geo_polygon(poly, projection, center_lon, None, true);
    for ring in &projected.fills {
        append_closed_ring(out, ring, mapper);
    }
}

pub(super) fn append_closed_ring(out: &mut String, ring: &[[f64; 2]], mapper: &DataMapper2D<'_>) {
    if ring.len() < 3 {
        return;
    }
    out.reserve(ring.len() * 16);
    let mut started = false;
    let mut count = 0usize;
    for &[px, py] in ring {
        if let Some((sx, sy)) = mapper.map_point(px, py) {
            if !started {
                if !out.is_empty() {
                    out.push(' ');
                }
                push_svg_cmd_xy(out, "M ", sx, sy);
                started = true;
            } else {
                push_svg_cmd_xy(out, " L ", sx, sy);
            }
            count += 1;
        }
    }
    if started && count >= 3 {
        out.push_str(" Z");
    }
}

pub(super) fn render_geo_feature_lines(
    out: &mut String,
    lines: &[&[(f64, f64)]],
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
    stroke_col: Color,
    stroke_width: f64,
) {
    if stroke_col.a <= 0.0 || stroke_width <= 0.0 {
        return;
    }
    let mut path_d = String::with_capacity(4096);
    for seg in project_geo_feature_lines(lines, projection, center_lon, None) {
        append_mapped_polyline(&mut path_d, &seg, mapper);
    }
    if !path_d.is_empty() {
        out.push_str("<path d=\"");
        out.push_str(&path_d);
        out.push_str("\" fill=\"none\" stroke=\"");
        push_svg_rgb(out, stroke_col);
        out.push_str("\" stroke-width=\"");
        push_fixed2(out, stroke_width);
        out.push_str("\" stroke-linecap=\"round\" stroke-linejoin=\"round\"");
        push_opacity_attr(out, "stroke-opacity", stroke_col.a);
        out.push_str("/>\n");
    }
}

pub(super) fn ensure_geo_hatch_pattern(
    out: &mut String,
    clip_id: &str,
    seen: &mut HashSet<String>,
    hatch: HatchPattern,
    color: Color,
    alpha: f32,
) -> Option<String> {
    if hatch.is_none() {
        return None;
    }
    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return None;
    }
    let slug = match hatch {
        HatchPattern::None => return None,
        HatchPattern::Slash => "slash",
        HatchPattern::BackSlash => "backslash",
        HatchPattern::Cross => "cross",
        HatchPattern::Plus => "plus",
        HatchPattern::Horizontal => "horiz",
        HatchPattern::Vertical => "vert",
        HatchPattern::Dots => "dots",
    };
    let [r8, g8, b8, _] = color.to_rgba8();
    let a8 = (eff_alpha * 255.0).round() as u8;
    let id = format!("{clip_id}-gh-{slug}-{r8:02x}{g8:02x}{b8:02x}-{a8:02x}");

    if seen.insert(id.clone()) {
        let rgb = color.to_svg_rgb();
        let opacity_attr = if eff_alpha < 0.999 {
            format!(" stroke-opacity=\"{eff_alpha:.3}\"")
        } else {
            String::new()
        };
        let fill_opacity_attr = if eff_alpha < 0.999 {
            format!(" fill-opacity=\"{eff_alpha:.3}\"")
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "<defs><pattern id=\"{id}\" width=\"6.00\" height=\"6.00\" patternUnits=\"userSpaceOnUse\">"
        );
        match hatch {
            HatchPattern::None => {}
            HatchPattern::Slash => {
                let _ = writeln!(
                    out,
                    "  <path d=\"M -1.50,7.50 L 7.50,-1.50 M -1.50,1.50 L 1.50,-1.50 M 4.50,7.50 L 7.50,4.50\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                );
            }
            HatchPattern::BackSlash => {
                let _ = writeln!(
                    out,
                    "  <path d=\"M -1.50,-1.50 L 7.50,7.50 M -1.50,4.50 L 1.50,7.50 M 4.50,-1.50 L 7.50,1.50\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                );
            }
            HatchPattern::Cross => {
                let _ = writeln!(
                    out,
                    "  <path d=\"M -1.50,7.50 L 7.50,-1.50 M -1.50,1.50 L 1.50,-1.50 M 4.50,7.50 L 7.50,4.50 M -1.50,-1.50 L 7.50,7.50 M -1.50,4.50 L 1.50,7.50 M 4.50,-1.50 L 7.50,1.50\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                );
            }
            HatchPattern::Horizontal => {
                let _ = writeln!(
                    out,
                    "  <path d=\"M 0.00,3.00 L 6.00,3.00\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                );
            }
            HatchPattern::Vertical => {
                let _ = writeln!(
                    out,
                    "  <path d=\"M 3.00,0.00 L 3.00,6.00\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                );
            }
            HatchPattern::Plus => {
                let _ = writeln!(
                    out,
                    "  <path d=\"M 0.00,3.00 L 6.00,3.00 M 3.00,0.00 L 3.00,6.00\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"0.75\" stroke-linecap=\"square\"{opacity_attr}/>"
                );
            }
            HatchPattern::Dots => {
                let _ = writeln!(
                    out,
                    "  <circle cx=\"1.50\" cy=\"1.50\" r=\"0.85\" fill=\"{rgb}\"{fill_opacity_attr}/><circle cx=\"4.50\" cy=\"4.50\" r=\"0.85\" fill=\"{rgb}\"{fill_opacity_attr}/>"
                );
            }
        }
        out.push_str("</pattern></defs>\n");
    }

    Some(id)
}
