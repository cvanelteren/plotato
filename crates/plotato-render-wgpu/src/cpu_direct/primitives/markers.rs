//! Direct `tiny-skia` marker drawing and pre-rendered marker stamp blitting.

use plotato_style::{Color, MarkerShape};
use resvg::tiny_skia::{
    FillRule, LineCap, LineJoin, Mask, Path, PathBuilder, Pixmap, Rect as SkiaRect, Stroke,
    Transform,
};

use super::{solid_paint, stroke_segment};

#[derive(Clone, Copy)]
pub(in crate::cpu_direct) struct MarkerStyle {
    pub(in crate::cpu_direct) size_px: f32,
    pub(in crate::cpu_direct) fill: Color,
    pub(in crate::cpu_direct) edgecolor: Option<Color>,
    pub(in crate::cpu_direct) edgewidth_px: f32,
    pub(in crate::cpu_direct) alpha: f32,
}

fn fill_and_stroke_marker_path(
    pixmap: &mut Pixmap,
    path: &Path,
    style: MarkerStyle,
    fill_alpha: f32,
    mask: Option<&Mask>,
) {
    if fill_alpha > 0.0 {
        let paint = solid_paint(style.fill, style.alpha, true);
        pixmap.fill_path(path, &paint, FillRule::Winding, Transform::identity(), mask);
    }
    if let Some(ec) = style.edgecolor
        && style.edgewidth_px > 0.0
    {
        let stroke_a = (ec.a * style.alpha).clamp(0.0, 1.0);
        if stroke_a > 0.0 {
            let paint = solid_paint(ec, style.alpha, true);
            let stroke = Stroke {
                width: style.edgewidth_px,
                line_join: LineJoin::Miter,
                ..Stroke::default()
            };
            pixmap.stroke_path(path, &paint, &stroke, Transform::identity(), mask);
        }
    }
}

fn build_regular_polygon_path(
    cx: f32,
    cy: f32,
    radius: f32,
    sides: usize,
    start_angle: f32,
) -> Option<Path> {
    let mut pb = PathBuilder::new();
    let step = std::f32::consts::TAU / (sides as f32);
    for i in 0..sides {
        let angle = start_angle + (i as f32) * step;
        let px = cx + radius * angle.cos();
        let py = cy + radius * angle.sin();
        if i == 0 {
            pb.move_to(px, py);
        } else {
            pb.line_to(px, py);
        }
    }
    pb.close();
    pb.finish()
}

fn build_closed_polyline_path(pts: &[(f32, f32)]) -> Option<Path> {
    let first = *pts.first()?;
    let mut pb = PathBuilder::new();
    pb.move_to(first.0, first.1);
    for &(px, py) in &pts[1..] {
        pb.line_to(px, py);
    }
    pb.close();
    pb.finish()
}

fn draw_stroked_marker_shape(
    pixmap: &mut Pixmap,
    shape: MarkerShape,
    pos: (f32, f32),
    r: f32,
    style: MarkerStyle,
    fill_alpha: f32,
    mask: Option<&Mask>,
) {
    let (cx, cy) = pos;
    let stroke_w = (r * 0.45).max(style.edgewidth_px).max(0.8);
    let (col, col_alpha) = if let Some(ec) = style.edgecolor
        && (ec.a * style.alpha) > 0.0
    {
        (ec, (ec.a * style.alpha).clamp(0.0, 1.0))
    } else {
        (style.fill, fill_alpha)
    };
    let stroke = Stroke {
        width: stroke_w,
        line_cap: LineCap::Butt,
        ..Stroke::default()
    };

    match shape {
        MarkerShape::Plus => {
            let mut pb = PathBuilder::new();
            pb.move_to(cx - r, cy);
            pb.line_to(cx + r, cy);
            pb.move_to(cx, cy - r);
            pb.line_to(cx, cy + r);
            if let Some(path) = pb.finish()
                && col_alpha > 0.0
            {
                let paint = solid_paint(col, style.alpha, true);
                pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), mask);
            }
        }
        MarkerShape::Cross => {
            let d = r * 0.78;
            let mut pb = PathBuilder::new();
            pb.move_to(cx - d, cy - d);
            pb.line_to(cx + d, cy + d);
            pb.move_to(cx - d, cy + d);
            pb.line_to(cx + d, cy - d);
            if let Some(path) = pb.finish()
                && col_alpha > 0.0
            {
                let paint = solid_paint(col, style.alpha, true);
                pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), mask);
            }
        }
        MarkerShape::HLine => {
            stroke_segment(
                pixmap,
                (cx - r, cy),
                (cx + r, cy),
                col,
                style.alpha,
                &stroke,
                mask,
            );
        }
        MarkerShape::VLine => {
            stroke_segment(
                pixmap,
                (cx, cy - r),
                (cx, cy + r),
                col,
                style.alpha,
                &stroke,
                mask,
            );
        }
        MarkerShape::TriDown
        | MarkerShape::TriUp
        | MarkerShape::TriLeft
        | MarkerShape::TriRight => {
            let s = r * 0.866_025_4;
            let h = r * 0.5;
            let prongs = match shape {
                MarkerShape::TriDown => [(cx, cy + r), (cx + s, cy - h), (cx - s, cy - h)],
                MarkerShape::TriUp => [(cx, cy - r), (cx + s, cy + h), (cx - s, cy + h)],
                MarkerShape::TriLeft => [(cx - r, cy), (cx + h, cy - s), (cx + h, cy + s)],
                MarkerShape::TriRight => [(cx + r, cy), (cx - h, cy - s), (cx - h, cy + s)],
                _ => unreachable!(),
            };
            for &(px, py) in &prongs {
                stroke_segment(pixmap, (cx, cy), (px, py), col, style.alpha, &stroke, mask);
            }
        }
        _ => {}
    }
}

/// Draw a single marker at pixel center `(cx, cy)` with pixel diameter `style.size_px`.
pub(in crate::cpu_direct) fn draw_marker_px(
    pixmap: &mut Pixmap,
    shape: MarkerShape,
    pos: (f32, f32),
    style: MarkerStyle,
    mask: Option<&Mask>,
) {
    let (cx, cy) = pos;
    if shape == MarkerShape::None || !cx.is_finite() || !cy.is_finite() || style.size_px <= 0.0 {
        return;
    }
    let r = 0.5 * style.size_px;
    let fill_alpha = (style.fill.a * style.alpha).clamp(0.0, 1.0);
    if fill_alpha <= 0.0 && style.edgecolor.is_none() {
        return;
    }

    match shape {
        MarkerShape::None => {}
        MarkerShape::Circle => {
            if let Some(path) = PathBuilder::from_circle(cx, cy, r) {
                fill_and_stroke_marker_path(pixmap, &path, style, fill_alpha, mask);
            }
        }
        MarkerShape::Square => {
            let side = 1.75 * r;
            let half = 0.5 * side;
            if let Some(rect) = SkiaRect::from_xywh(cx - half, cy - half, side, side) {
                let path = PathBuilder::from_rect(rect);
                fill_and_stroke_marker_path(pixmap, &path, style, fill_alpha, mask);
            }
        }
        MarkerShape::TriangleUp => {
            let r_tri = r * 1.15;
            let dx = r_tri * 0.866_025_4;
            let dy_bot = r_tri * 0.55;
            if let Some(path) = build_closed_polyline_path(&[
                (cx, cy - r_tri),
                (cx + dx, cy + dy_bot),
                (cx - dx, cy + dy_bot),
            ]) {
                fill_and_stroke_marker_path(pixmap, &path, style, fill_alpha, mask);
            }
        }
        MarkerShape::TriangleDown => {
            let r_tri = r * 1.15;
            let dx = r_tri * 0.866_025_4;
            let dy_top = r_tri * 0.55;
            if let Some(path) = build_closed_polyline_path(&[
                (cx, cy + r_tri),
                (cx + dx, cy - dy_top),
                (cx - dx, cy - dy_top),
            ]) {
                fill_and_stroke_marker_path(pixmap, &path, style, fill_alpha, mask);
            }
        }
        MarkerShape::TriangleRight => {
            let r_tri = r * 1.15;
            let dy = r_tri * 0.866_025_4;
            let dx_left = r_tri * 0.55;
            if let Some(path) = build_closed_polyline_path(&[
                (cx + r_tri, cy),
                (cx - dx_left, cy + dy),
                (cx - dx_left, cy - dy),
            ]) {
                fill_and_stroke_marker_path(pixmap, &path, style, fill_alpha, mask);
            }
        }
        MarkerShape::TriangleLeft => {
            let r_tri = r * 1.15;
            let dy = r_tri * 0.866_025_4;
            let dx_right = r_tri * 0.55;
            if let Some(path) = build_closed_polyline_path(&[
                (cx - r_tri, cy),
                (cx + dx_right, cy - dy),
                (cx + dx_right, cy + dy),
            ]) {
                fill_and_stroke_marker_path(pixmap, &path, style, fill_alpha, mask);
            }
        }
        MarkerShape::Diamond => {
            let r_d = r * 1.12;
            let verts = plotato_core::render_math::diamond_vertices(
                f64::from(cx),
                f64::from(cy),
                f64::from(r_d),
            );
            let pts = [
                (verts[0][0] as f32, verts[0][1] as f32),
                (verts[1][0] as f32, verts[1][1] as f32),
                (verts[2][0] as f32, verts[2][1] as f32),
                (verts[3][0] as f32, verts[3][1] as f32),
            ];
            if let Some(path) = build_closed_polyline_path(&pts) {
                fill_and_stroke_marker_path(pixmap, &path, style, fill_alpha, mask);
            }
        }
        MarkerShape::Star => {
            let r_outer = r * 1.2;
            let r_inner = r * 0.48;
            let mut pb = PathBuilder::new();
            for i in 0..10u32 {
                let rad = if i.is_multiple_of(2) {
                    r_outer
                } else {
                    r_inner
                };
                let angle =
                    -std::f32::consts::FRAC_PI_2 + (i as f32) * (std::f32::consts::PI / 5.0);
                let px = cx + rad * angle.cos();
                let py = cy + rad * angle.sin();
                if i == 0 {
                    pb.move_to(px, py);
                } else {
                    pb.line_to(px, py);
                }
            }
            pb.close();
            if let Some(path) = pb.finish() {
                fill_and_stroke_marker_path(pixmap, &path, style, fill_alpha, mask);
            }
        }
        MarkerShape::Hexagon => {
            if let Some(path) =
                build_regular_polygon_path(cx, cy, r * 1.08, 6, -std::f32::consts::FRAC_PI_6)
            {
                fill_and_stroke_marker_path(pixmap, &path, style, fill_alpha, mask);
            }
        }
        MarkerShape::Pentagon => {
            if let Some(path) =
                build_regular_polygon_path(cx, cy, r * 1.1, 5, -std::f32::consts::FRAC_PI_2)
            {
                fill_and_stroke_marker_path(pixmap, &path, style, fill_alpha, mask);
            }
        }
        MarkerShape::Octagon => {
            if let Some(path) =
                build_regular_polygon_path(cx, cy, r * 1.05, 8, std::f32::consts::FRAC_PI_8)
            {
                fill_and_stroke_marker_path(pixmap, &path, style, fill_alpha, mask);
            }
        }
        MarkerShape::HalfCircleLeft => {
            if fill_alpha > 0.0 {
                // Left semicircle from top (cx, cy - r) counter-clockwise to bottom (cx, cy + r)
                let k = r * 0.552_284_8;
                let mut pb = PathBuilder::new();
                pb.move_to(cx, cy - r);
                pb.cubic_to(cx - k, cy - r, cx - r, cy - k, cx - r, cy);
                pb.cubic_to(cx - r, cy + k, cx - k, cy + r, cx, cy + r);
                pb.close();
                if let Some(path) = pb.finish() {
                    let paint = solid_paint(style.fill, style.alpha, true);
                    pixmap.fill_path(
                        &path,
                        &paint,
                        FillRule::Winding,
                        Transform::identity(),
                        mask,
                    );
                }
            }
            if let Some(ec) = style.edgecolor
                && style.edgewidth_px > 0.0
            {
                let stroke_a = (ec.a * style.alpha).clamp(0.0, 1.0);
                if stroke_a > 0.0
                    && let Some(path) = PathBuilder::from_circle(cx, cy, r)
                {
                    let paint = solid_paint(ec, style.alpha, true);
                    let stroke = Stroke {
                        width: style.edgewidth_px,
                        ..Stroke::default()
                    };
                    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), mask);
                }
            }
        }
        MarkerShape::XFilled => {
            let h = r * 0.5;
            let a = r;
            let pts = [
                (cx - h, cy - a),
                (cx, cy - h),
                (cx + h, cy - a),
                (cx + a, cy - h),
                (cx + h, cy),
                (cx + a, cy + h),
                (cx + h, cy + a),
                (cx, cy + h),
                (cx - h, cy + a),
                (cx - a, cy + h),
                (cx - h, cy),
                (cx - a, cy - h),
            ];
            if let Some(path) = build_closed_polyline_path(&pts) {
                fill_and_stroke_marker_path(pixmap, &path, style, fill_alpha, mask);
            }
        }
        MarkerShape::PlusFilled => {
            let t = r / 3.0;
            let a = r;
            let pts = [
                (cx - t, cy - a),
                (cx + t, cy - a),
                (cx + t, cy - t),
                (cx + a, cy - t),
                (cx + a, cy + t),
                (cx + t, cy + t),
                (cx + t, cy + a),
                (cx - t, cy + a),
                (cx - t, cy + t),
                (cx - a, cy + t),
                (cx - a, cy - t),
                (cx - t, cy - t),
            ];
            if let Some(path) = build_closed_polyline_path(&pts) {
                fill_and_stroke_marker_path(pixmap, &path, style, fill_alpha, mask);
            }
        }
        MarkerShape::Point => {
            if let Some(path) = PathBuilder::from_circle(cx, cy, r * 0.45) {
                fill_and_stroke_marker_path(pixmap, &path, style, fill_alpha, mask);
            }
        }
        MarkerShape::Pixel => {
            let half = r * 0.35;
            let side = 2.0 * half;
            if let Some(rect) = SkiaRect::from_xywh(cx - half, cy - half, side, side) {
                let path = PathBuilder::from_rect(rect);
                fill_and_stroke_marker_path(pixmap, &path, style, fill_alpha, mask);
            }
        }
        MarkerShape::Plus
        | MarkerShape::Cross
        | MarkerShape::HLine
        | MarkerShape::VLine
        | MarkerShape::TriDown
        | MarkerShape::TriUp
        | MarkerShape::TriLeft
        | MarkerShape::TriRight => {
            draw_stroked_marker_shape(pixmap, shape, pos, r, style, fill_alpha, mask);
        }
    }
}
