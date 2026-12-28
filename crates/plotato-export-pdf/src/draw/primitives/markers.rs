//! Vector marker path construction and single-marker PDF drawing.

use super::super::prelude::*;
use super::{make_fill, make_stroke, push_circle_path, stroke_line};

#[inline]
pub(in super::super) fn push_marker_to_builder(
    pb: &mut PathBuilder,
    x: f32,
    y: f32,
    r: f32,
    shape: MarkerShape,
) {
    match shape {
        MarkerShape::None => {}
        MarkerShape::Plus => {
            pb.move_to(x - r, y);
            pb.line_to(x + r, y);
            pb.move_to(x, y - r);
            pb.line_to(x, y + r);
        }
        MarkerShape::Cross => {
            let d = r * 0.72;
            pb.move_to(x - d, y - d);
            pb.line_to(x + d, y + d);
            pb.move_to(x - d, y + d);
            pb.line_to(x + d, y - d);
        }
        MarkerShape::Circle => push_circle_path(pb, x, y, r),
        MarkerShape::Square => {
            if let Some(kr) = KRect::from_xywh(x - r, y - r, 2.0 * r, 2.0 * r) {
                pb.push_rect(kr);
            }
        }
        MarkerShape::TriangleUp => {
            let dx = r * 0.866_025_4;
            let dy = r * 0.5;
            pb.move_to(x, y - r);
            pb.line_to(x + dx, y + dy);
            pb.line_to(x - dx, y + dy);
            pb.close();
        }
        MarkerShape::TriangleDown => {
            let dx = r * 0.866_025_4;
            let dy = r * 0.5;
            pb.move_to(x, y + r);
            pb.line_to(x + dx, y - dy);
            pb.line_to(x - dx, y - dy);
            pb.close();
        }
        MarkerShape::Diamond => {
            let verts = plotato_core::render_math::diamond_vertices(
                f64::from(x),
                f64::from(y),
                f64::from(r),
            );
            pb.move_to(verts[0][0] as f32, verts[0][1] as f32);
            pb.line_to(verts[1][0] as f32, verts[1][1] as f32);
            pb.line_to(verts[2][0] as f32, verts[2][1] as f32);
            pb.line_to(verts[3][0] as f32, verts[3][1] as f32);
            pb.close();
        }
        MarkerShape::Star => {
            let outer = r * 1.15;
            let inner = outer * 0.42;
            for k in 0..10 {
                let rad = if k % 2 == 0 { outer } else { inner };
                let ang = -std::f32::consts::FRAC_PI_2 + (k as f32) * std::f32::consts::PI / 5.0;
                let px = x + rad * ang.cos();
                let py = y + rad * ang.sin();
                if k == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
        }
        MarkerShape::Hexagon => {
            for k in 0..6 {
                let ang = (k as f32) * std::f32::consts::FRAC_PI_3;
                let px = x + r * ang.cos();
                let py = y + r * ang.sin();
                if k == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
        }
        MarkerShape::HalfCircleLeft => push_half_circle_left_path(pb, x, y, r),
        MarkerShape::HLine => {
            pb.move_to(x - r, y);
            pb.line_to(x + r, y);
        }
        MarkerShape::VLine => {
            pb.move_to(x, y - r);
            pb.line_to(x, y + r);
        }
        MarkerShape::XFilled => {
            let h = r * 0.5;
            let pts = [
                (x - h, y - r),
                (x, y - h),
                (x + h, y - r),
                (x + r, y - h),
                (x + h, y),
                (x + r, y + h),
                (x + h, y + r),
                (x, y + h),
                (x - h, y + r),
                (x - r, y + h),
                (x - h, y),
                (x - r, y - h),
            ];
            pb.move_to(pts[0].0, pts[0].1);
            for &(px, py) in &pts[1..] {
                pb.line_to(px, py);
            }
            pb.close();
        }
        MarkerShape::PlusFilled => {
            let t = r / 3.0;
            let pts = [
                (x - t, y - r),
                (x + t, y - r),
                (x + t, y - t),
                (x + r, y - t),
                (x + r, y + t),
                (x + t, y + t),
                (x + t, y + r),
                (x - t, y + r),
                (x - t, y + t),
                (x - r, y + t),
                (x - r, y - t),
                (x - t, y - t),
            ];
            pb.move_to(pts[0].0, pts[0].1);
            for &(px, py) in &pts[1..] {
                pb.line_to(px, py);
            }
            pb.close();
        }
        MarkerShape::TriangleRight => {
            let rt = r * 1.15;
            let dy = rt * 0.866_025_4;
            let dx = rt * 0.55;
            pb.move_to(x + rt, y);
            pb.line_to(x - dx, y + dy);
            pb.line_to(x - dx, y - dy);
            pb.close();
        }
        MarkerShape::TriangleLeft => {
            let rt = r * 1.15;
            let dy = rt * 0.866_025_4;
            let dx = rt * 0.55;
            pb.move_to(x - rt, y);
            pb.line_to(x + dx, y - dy);
            pb.line_to(x + dx, y + dy);
            pb.close();
        }
        MarkerShape::Pentagon => {
            let rp = r * 1.1;
            for k in 0..5 {
                let ang =
                    -std::f32::consts::FRAC_PI_2 + (k as f32) * (2.0 * std::f32::consts::PI / 5.0);
                let px = x + rp * ang.cos();
                let py = y + rp * ang.sin();
                if k == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
        }
        MarkerShape::Octagon => {
            let ro = r * 1.05;
            for k in 0..8 {
                let ang = std::f32::consts::FRAC_PI_8 + (k as f32) * std::f32::consts::FRAC_PI_4;
                let px = x + ro * ang.cos();
                let py = y + ro * ang.sin();
                if k == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
        }
        MarkerShape::Point => push_circle_path(pb, x, y, r * 0.45),
        MarkerShape::Pixel => {
            let h = r * 0.35;
            if let Some(kr) = KRect::from_xywh(x - h, y - h, 2.0 * h, 2.0 * h) {
                pb.push_rect(kr);
            }
        }
        MarkerShape::TriDown => {
            let s = r * 0.866_025_4;
            let h = r * 0.5;
            pb.move_to(x, y);
            pb.line_to(x, y + r);
            pb.move_to(x, y);
            pb.line_to(x + s, y - h);
            pb.move_to(x, y);
            pb.line_to(x - s, y - h);
        }
        MarkerShape::TriUp => {
            let s = r * 0.866_025_4;
            let h = r * 0.5;
            pb.move_to(x, y);
            pb.line_to(x, y - r);
            pb.move_to(x, y);
            pb.line_to(x + s, y + h);
            pb.move_to(x, y);
            pb.line_to(x - s, y + h);
        }
        MarkerShape::TriLeft => {
            let s = r * 0.866_025_4;
            let h = r * 0.5;
            pb.move_to(x, y);
            pb.line_to(x - r, y);
            pb.move_to(x, y);
            pb.line_to(x + h, y - s);
            pb.move_to(x, y);
            pb.line_to(x + h, y + s);
        }
        MarkerShape::TriRight => {
            let s = r * 0.866_025_4;
            let h = r * 0.5;
            pb.move_to(x, y);
            pb.line_to(x + r, y);
            pb.move_to(x, y);
            pb.line_to(x - h, y - s);
            pb.move_to(x, y);
            pb.line_to(x - h, y + s);
        }
    }
}

fn push_half_circle_left_path(pb: &mut PathBuilder, cx: f32, cy: f32, r: f32) {
    const K: f32 = 0.552_284_8;
    let kr = K * r;
    pb.move_to(cx, cy - r);
    pb.cubic_to(cx - kr, cy - r, cx - r, cy - kr, cx - r, cy);
    pb.cubic_to(cx - r, cy + kr, cx - kr, cy + r, cx, cy + r);
    pb.close();
}

pub(in super::super) fn draw_marker(
    surface: &mut Surface<'_>,
    cx: f64,
    cy: f64,
    radius: f64,
    shape: MarkerShape,
    fill: Color,
    edge: Option<(Color, f64)>,
) {
    if shape == MarkerShape::None
        || !cx.is_finite()
        || !cy.is_finite()
        || !radius.is_finite()
        || radius <= 0.0
    {
        return;
    }
    let x = cx as f32;
    let y = cy as f32;
    let r = radius as f32;

    match shape {
        MarkerShape::None => {}
        MarkerShape::Plus => {
            let sw = edge.map(|(_, w)| w).unwrap_or(1.1).max(0.8);
            let col = edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
            stroke_line(
                surface,
                [cx - radius, cy],
                [cx + radius, cy],
                col,
                sw,
                &[],
                LineCap::Round,
            );
            stroke_line(
                surface,
                [cx, cy - radius],
                [cx, cy + radius],
                col,
                sw,
                &[],
                LineCap::Round,
            );
        }
        MarkerShape::Cross => {
            let d = radius * 0.72;
            let sw = edge.map(|(_, w)| w).unwrap_or(1.1).max(0.8);
            let col = edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
            stroke_line(
                surface,
                [cx - d, cy - d],
                [cx + d, cy + d],
                col,
                sw,
                &[],
                LineCap::Round,
            );
            stroke_line(
                surface,
                [cx - d, cy + d],
                [cx + d, cy - d],
                col,
                sw,
                &[],
                LineCap::Round,
            );
        }
        MarkerShape::HLine => {
            let sw = (radius * 0.45)
                .max(edge.map(|(_, w)| w).unwrap_or(0.0))
                .max(0.8);
            let col = edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
            stroke_line(
                surface,
                [cx - radius, cy],
                [cx + radius, cy],
                col,
                sw,
                &[],
                LineCap::Butt,
            );
        }
        MarkerShape::VLine => {
            let sw = (radius * 0.45)
                .max(edge.map(|(_, w)| w).unwrap_or(0.0))
                .max(0.8);
            let col = edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
            stroke_line(
                surface,
                [cx, cy - radius],
                [cx, cy + radius],
                col,
                sw,
                &[],
                LineCap::Butt,
            );
        }
        MarkerShape::HalfCircleLeft => {
            if fill.a > 0.0 {
                let mut pb = PathBuilder::new();
                push_half_circle_left_path(&mut pb, x, y, r);
                if let Some(path) = pb.finish() {
                    surface.set_fill(Some(make_fill(fill)));
                    surface.set_stroke(None);
                    surface.draw_path(&path);
                }
            }
            if let Some((ec, ew)) = edge
                && let Some(s) = make_stroke(ec, ew, &[], LineCap::Round, LineJoin::Round)
            {
                let mut pb = PathBuilder::new();
                push_circle_path(&mut pb, x, y, r);
                if let Some(path) = pb.finish() {
                    surface.set_fill(None);
                    surface.set_stroke(Some(s));
                    surface.draw_path(&path);
                }
            }
        }
        MarkerShape::TriDown
        | MarkerShape::TriUp
        | MarkerShape::TriLeft
        | MarkerShape::TriRight => {
            let sw = edge
                .map(|(_, w)| w)
                .unwrap_or((radius * 0.45).max(1.1))
                .max(0.8);
            let col = edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
            let s = radius * 0.866_025_4;
            let h = radius * 0.5;
            let prongs = match shape {
                MarkerShape::TriDown => [(cx, cy + radius), (cx + s, cy - h), (cx - s, cy - h)],
                MarkerShape::TriUp => [(cx, cy - radius), (cx + s, cy + h), (cx - s, cy + h)],
                MarkerShape::TriLeft => [(cx - radius, cy), (cx + h, cy - s), (cx + h, cy + s)],
                MarkerShape::TriRight => [(cx + radius, cy), (cx - h, cy - s), (cx - h, cy + s)],
                _ => unreachable!(),
            };
            for &(px, py) in &prongs {
                stroke_line(surface, [cx, cy], [px, py], col, sw, &[], LineCap::Butt);
            }
        }
        _ => {
            let mut pb = PathBuilder::new();
            push_marker_to_builder(&mut pb, x, y, r, shape);
            if let Some(path) = pb.finish() {
                let f = (fill.a > 0.0).then(|| make_fill(fill));
                let s = edge
                    .and_then(|(ec, ew)| make_stroke(ec, ew, &[], LineCap::Round, LineJoin::Round));
                if f.is_some() || s.is_some() {
                    surface.set_fill(f);
                    surface.set_stroke(s);
                    surface.draw_path(&path);
                }
            }
        }
    }
}
