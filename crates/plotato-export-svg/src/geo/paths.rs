use super::orthographic::{orthographic_clip_polygon, orthographic_clip_polyline};
use crate::util::{DataMapper2D, push_dash_attr, push_opacity_attr};
use plotato_core::PatchSpec;
use plotato_geo::{
    GeoProjection, prepare_polygon_for_projection, project_lonlat_shifted,
    project_polyline_lonlat_shifted, projection_bounds,
};
use plotato_style::{Color, LineStyle};
use std::f64::consts::TAU;
use std::fmt::Write as _;

pub(super) fn build_closed_path(pts: &[[f64; 2]], mapper: &DataMapper2D<'_>) -> String {
    let mut d = String::new();
    let mut started = false;
    for &[px, py] in pts {
        if let Some((sx, sy)) = mapper.map_point(px, py) {
            if !started {
                let _ = write!(d, "M {sx:.2} {sy:.2}");
                started = true;
            } else {
                let _ = write!(d, " L {sx:.2} {sy:.2}");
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
    let mut started = false;
    for &[px, py] in pts {
        if let Some((sx, sy)) = mapper.map_point(px, py) {
            if !started {
                if !out.is_empty() {
                    out.push(' ');
                }
                let _ = write!(out, "M {sx:.2} {sy:.2}");
                started = true;
            } else {
                let _ = write!(out, " L {sx:.2} {sy:.2}");
            }
        } else {
            started = false;
        }
    }
}

fn has_non_meridian_seam(proj: GeoProjection) -> bool {
    matches!(
        proj,
        GeoProjection::InterruptedGoodeHomolosine { .. }
            | GeoProjection::Healpix { .. }
            | GeoProjection::Spilhaus
            | GeoProjection::ObliqueMercator { .. }
            | GeoProjection::TwoPointEquidistant { .. }
    )
}

fn project_seam_safe_polygon_rings(
    poly: &[(f64, f64)],
    projection: GeoProjection,
    center_lon: f64,
) -> Vec<Vec<[f64; 2]>> {
    let mut segs = project_polyline_lonlat_shifted(poly, projection, center_lon);
    if segs.is_empty() {
        return Vec::new();
    }
    let (xmin, xmax, ymin, ymax) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax - xmin).abs().max(1e-6);
    let jump_y = 0.45 * (ymax - ymin).abs().max(1e-6);
    let is_jump =
        |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() > jump_x || (a[1] - b[1]).abs() > jump_y;
    if segs.len() >= 2
        && let (Some(&first_pt), Some(&last_pt)) = (
            segs.first().and_then(|s| s.first()),
            segs.last().and_then(|s| s.last()),
        )
        && !is_jump(last_pt, first_pt)
        && let Some(mut tail) = segs.pop()
    {
        let head = segs.remove(0);
        tail.extend(head);
        segs.insert(0, tail);
    }
    segs.into_iter()
        .filter(|seg| {
            seg.len() >= 3
                && seg
                    .first()
                    .zip(seg.last())
                    .is_some_and(|(&a, &b)| !is_jump(a, b))
        })
        .collect()
}

pub(super) fn append_land_polygon_path(
    out: &mut String,
    poly: &[(f64, f64)],
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    if poly.len() < 3 {
        return;
    }

    if let GeoProjection::Orthographic {
        center_lon: ortho_lon,
        center_lat: ortho_lat,
    } = projection
    {
        let clipped = orthographic_clip_polygon(poly, ortho_lon, ortho_lat);
        for ring in &clipped.fills {
            append_closed_ring(out, ring, mapper);
        }
        return;
    }

    if has_non_meridian_seam(projection) {
        for ring in project_seam_safe_polygon_rings(poly, projection, center_lon) {
            append_closed_ring(out, &ring, mapper);
        }
        return;
    }

    // Pure-Rust antimeridian splitting, polar-cap closure, and polar seam cleanup.
    for piece in prepare_polygon_for_projection(poly, projection, center_lon) {
        let mut ring = Vec::with_capacity(piece.len());
        for &(lon, lat) in &piece {
            if let Some(p) = project_lonlat_shifted(lon, lat, projection, center_lon) {
                ring.push(p);
            }
        }
        if ring.len() >= 3 {
            append_closed_ring(out, &ring, mapper);
        }
    }
}

pub(super) fn append_closed_ring(out: &mut String, ring: &[[f64; 2]], mapper: &DataMapper2D<'_>) {
    if ring.len() < 3 {
        return;
    }
    let mut started = false;
    let mut count = 0usize;
    for &[px, py] in ring {
        if let Some((sx, sy)) = mapper.map_point(px, py) {
            if !started {
                if !out.is_empty() {
                    out.push(' ');
                }
                let _ = write!(out, "M {sx:.2} {sy:.2}");
                started = true;
            } else {
                let _ = write!(out, " L {sx:.2} {sy:.2}");
            }
            count += 1;
        }
    }
    if started && count >= 3 {
        out.push_str(" Z");
    }
}

pub(super) fn render_geo_patch(
    out: &mut String,
    patch: &PatchSpec,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    match patch {
        PatchSpec::Polygon {
            points,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            if points.len() < 3 {
                return;
            }
            let lonlat: Vec<(f64, f64)> = points.iter().map(|&[lon, lat]| (lon, lat)).collect();
            let mut d = String::new();
            append_land_polygon_path(&mut d, &lonlat, projection, center_lon, mapper);
            if d.is_empty() {
                return;
            }
            let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
            let _ = write!(out, "<path d=\"{d}\"");
            if fill_alpha > 0.0 {
                let _ = write!(out, " fill=\"{}\"", facecolor.to_svg_rgb());
                push_opacity_attr(out, "fill-opacity", fill_alpha);
            } else {
                out.push_str(" fill=\"none\"");
            }
            if let Some(ec) = edgecolor
                && *edgewidth > 0.0
            {
                let sa = (ec.a * alpha).clamp(0.0, 1.0);
                if sa > 0.0 {
                    let _ = write!(
                        out,
                        " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\" stroke-linejoin=\"round\"",
                        ec.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", sa);
                }
            }
            out.push_str("/>\n");
        }
        PatchSpec::Circle {
            cx,
            cy,
            radius,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            if !cx.is_finite() || !cy.is_finite() || !radius.is_finite() || *radius <= 0.0 {
                return;
            }
            let n_seg = 48usize;
            let lonlat: Vec<(f64, f64)> = (0..n_seg)
                .map(|k| {
                    let a = TAU * k as f64 / n_seg as f64;
                    (
                        cx + radius * a.cos(),
                        (cy + radius * a.sin()).clamp(-89.9, 89.9),
                    )
                })
                .collect();
            let mut d = String::new();
            append_land_polygon_path(&mut d, &lonlat, projection, center_lon, mapper);
            if d.is_empty() {
                return;
            }
            let fill_alpha = (facecolor.a * alpha).clamp(0.0, 1.0);
            let _ = write!(out, "<path d=\"{d}\"");
            if fill_alpha > 0.0 {
                let _ = write!(out, " fill=\"{}\"", facecolor.to_svg_rgb());
                push_opacity_attr(out, "fill-opacity", fill_alpha);
            } else {
                out.push_str(" fill=\"none\"");
            }
            if let Some(ec) = edgecolor
                && *edgewidth > 0.0
            {
                let sa = (ec.a * alpha).clamp(0.0, 1.0);
                if sa > 0.0 {
                    let _ = write!(
                        out,
                        " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\" stroke-linejoin=\"round\"",
                        ec.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", sa);
                }
            }
            out.push_str("/>\n");
        }
        PatchSpec::HLine {
            y,
            color,
            linewidth,
            linestyle,
            alpha,
            ..
        } => {
            let sa = (color.a * alpha).clamp(0.0, 1.0);
            if *linewidth <= 0.0 || sa <= 0.0 || *linestyle == LineStyle::None {
                return;
            }
            let pts: Vec<(f64, f64)> = (-180..=180)
                .step_by(4)
                .map(|lon| (lon as f64, *y))
                .collect();
            let mut d = String::new();
            for seg in project_polyline_lonlat_shifted(&pts, projection, center_lon) {
                append_mapped_polyline(&mut d, &seg, mapper);
            }
            if !d.is_empty() {
                let _ = write!(
                    out,
                    "<path d=\"{d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\"",
                    color.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", sa);
                push_dash_attr(out, *linestyle, *linewidth);
                out.push_str("/>\n");
            }
        }
        PatchSpec::VLine {
            x,
            color,
            linewidth,
            linestyle,
            alpha,
            ..
        } => {
            let sa = (color.a * alpha).clamp(0.0, 1.0);
            if *linewidth <= 0.0 || sa <= 0.0 || *linestyle == LineStyle::None {
                return;
            }
            let pts: Vec<(f64, f64)> = (-85..=85).step_by(3).map(|lat| (*x, lat as f64)).collect();
            let mut d = String::new();
            for seg in project_polyline_lonlat_shifted(&pts, projection, center_lon) {
                append_mapped_polyline(&mut d, &seg, mapper);
            }
            if !d.is_empty() {
                let _ = write!(
                    out,
                    "<path d=\"{d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\"",
                    color.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", sa);
                push_dash_attr(out, *linestyle, *linewidth);
                out.push_str("/>\n");
            }
        }
        _ => {}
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
    let mut path_d = String::new();
    if let GeoProjection::Orthographic {
        center_lon: ortho_lon,
        center_lat: ortho_lat,
    } = projection
    {
        for line in lines {
            let segs = orthographic_clip_polyline(line, ortho_lon, ortho_lat);
            for seg in &segs {
                append_mapped_polyline(&mut path_d, seg, mapper);
            }
        }
    } else {
        for line in lines {
            let segs = project_polyline_lonlat_shifted(line, projection, center_lon);
            for seg in &segs {
                append_mapped_polyline(&mut path_d, seg, mapper);
            }
        }
    }
    if !path_d.is_empty() {
        let _ = write!(
            out,
            "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{stroke_width:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
            stroke_col.to_svg_rgb()
        );
        push_opacity_attr(out, "stroke-opacity", stroke_col.a);
        out.push_str("/>\n");
    }
}
