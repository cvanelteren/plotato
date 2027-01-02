//! Shared PDF paint, path, clipping, marker, hatch, and dense scatter rasterization primitives.

mod batcher;
mod hatch;
mod markers;
mod scatter_raster;
mod scatter_stamp;

pub(super) use batcher::{ColorPathBatcher, StrokePathBatcher};
pub(super) use hatch::{
    draw_hatch_in_path, draw_hatch_in_rect, effective_hatch, hatch_stroke_color, polygon_bounds,
};
pub(super) use markers::{draw_marker, push_marker_to_builder};
pub(super) use scatter_raster::{PDF_SCATTER_RASTER_THRESHOLD, rasterize_dense_scatter_to_pdf};
pub(super) use scatter_stamp::{MAX_STAMP_RADIUS_PX, rasterize_const_circle_scatter_fast};

use super::prelude::*;

// ---------------------------------------------------------------------------
// Paint, Path & Balanced Clip Helpers
// ---------------------------------------------------------------------------

#[inline]
pub(super) fn to_rgb_opacity(c: Color) -> (rgb::Color, NormalizedF32) {
    let [r, g, b, _] = c.to_rgba8();
    let clamped = if c.a.is_finite() {
        plotato_core::render_math::effective_alpha(f64::from(c.a), 1.0) as f32
    } else {
        c.a.clamp(0.0, 1.0)
    };
    let op = NormalizedF32::new(clamped).unwrap_or(NormalizedF32::ONE);
    (rgb::Color::new(r, g, b), op)
}

#[inline]
pub(super) fn make_fill(c: Color) -> Fill {
    let (rgb_c, opacity) = to_rgb_opacity(c);
    Fill {
        paint: rgb_c.into(),
        opacity,
        rule: FillRule::NonZero,
    }
}

pub(super) fn make_stroke(
    c: Color,
    width: f64,
    dash: &[f64],
    cap: LineCap,
    join: LineJoin,
) -> Option<Stroke> {
    make_stroke_with_offset(c, width, dash, 0.0, cap, join)
}

pub(super) fn make_stroke_with_offset(
    c: Color,
    width: f64,
    dash: &[f64],
    dash_offset: f64,
    cap: LineCap,
    join: LineJoin,
) -> Option<Stroke> {
    if c.a <= 0.0 || !width.is_finite() || width <= 0.0 {
        return None;
    }
    let (rgb_c, opacity) = to_rgb_opacity(c);
    let dash_arr: Vec<f32> = dash
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v as f32)
        .collect();
    let offset = if dash_offset.is_finite() {
        dash_offset as f32
    } else {
        0.0
    };
    let stroke_dash = if dash_arr.is_empty() {
        None
    } else {
        Some(StrokeDash {
            array: dash_arr,
            offset,
        })
    };
    Some(Stroke {
        paint: rgb_c.into(),
        width: width as f32,
        miter_limit: 10.0,
        line_cap: cap,
        line_join: join,
        opacity,
        dash: stroke_dash,
    })
}

#[inline]
pub(super) fn to_krilla_cap(cap: plotato_style::LineCap) -> LineCap {
    match cap {
        plotato_style::LineCap::Butt => LineCap::Butt,
        plotato_style::LineCap::Round => LineCap::Round,
        plotato_style::LineCap::Square => LineCap::Square,
    }
}

pub(super) fn resolve_line_dash_and_cap(
    linestyle: LineStyle,
    linewidth: f64,
    dash_pattern: Option<&[f64]>,
    capstyle: Option<plotato_style::LineCap>,
) -> (Vec<f64>, LineCap) {
    let (dash, _) =
        plotato_core::render_math::resolve_dashes_pt(linestyle, linewidth, dash_pattern);
    let cap = capstyle.map(to_krilla_cap).unwrap_or_else(|| {
        if dash.is_empty() {
            LineCap::Round
        } else {
            LineCap::Butt
        }
    });
    (dash, cap)
}

pub(super) fn krect(r: Rect) -> Option<KRect> {
    if !r.x.is_finite()
        || !r.y.is_finite()
        || !r.width.is_finite()
        || !r.height.is_finite()
        || r.width <= 0.0
        || r.height <= 0.0
    {
        return None;
    }
    KRect::from_xywh(r.x as f32, r.y as f32, r.width as f32, r.height as f32)
}

pub(super) fn fill_rect(surface: &mut Surface<'_>, r: Rect, color: Color) {
    if color.a <= 0.0 {
        return;
    }
    let Some(kr) = krect(r) else {
        return;
    };
    let mut pb = PathBuilder::new();
    pb.push_rect(kr);
    if let Some(path) = pb.finish() {
        surface.set_fill(Some(make_fill(color)));
        surface.set_stroke(None);
        surface.draw_path(&path);
    }
}

pub(super) fn fill_stroke_rect(
    surface: &mut Surface<'_>,
    r: Rect,
    fill: Option<Color>,
    stroke: Option<(Color, f64)>,
) {
    let Some(kr) = krect(r) else {
        return;
    };
    let mut pb = PathBuilder::new();
    pb.push_rect(kr);
    let Some(path) = pb.finish() else {
        return;
    };
    let f = fill.filter(|c| c.a > 0.0).map(make_fill);
    let s = stroke.and_then(|(c, w)| make_stroke(c, w, &[], LineCap::Butt, LineJoin::Miter));
    if f.is_none() && s.is_none() {
        return;
    }
    surface.set_fill(f);
    surface.set_stroke(s);
    surface.draw_path(&path);
}

#[inline]
pub(super) fn push_line_to_builder(pb: &mut PathBuilder, p0: [f64; 2], p1: [f64; 2]) {
    if p0[0].is_finite() && p0[1].is_finite() && p1[0].is_finite() && p1[1].is_finite() {
        pb.move_to(p0[0] as f32, p0[1] as f32);
        pb.line_to(p1[0] as f32, p1[1] as f32);
    }
}

#[inline]
pub(super) fn push_polyline_to_builder(pb: &mut PathBuilder, pts: &[[f64; 2]], closed: bool) {
    let mut started = false;
    let mut count = 0usize;
    for p in pts {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if !started {
            pb.move_to(p[0] as f32, p[1] as f32);
            started = true;
        } else {
            pb.line_to(p[0] as f32, p[1] as f32);
        }
        count += 1;
    }
    if closed && count >= 3 {
        pb.close();
    }
}

pub(super) fn stroke_builder(
    surface: &mut Surface<'_>,
    pb: PathBuilder,
    color: Color,
    width: f64,
    dash: &[f64],
    cap: LineCap,
    join: LineJoin,
) {
    stroke_builder_with_offset(surface, pb, color, width, (dash, 0.0), cap, join);
}

pub(super) fn stroke_builder_with_offset(
    surface: &mut Surface<'_>,
    pb: PathBuilder,
    color: Color,
    width: f64,
    dash: (&[f64], f64),
    cap: LineCap,
    join: LineJoin,
) {
    let Some(stroke) = make_stroke_with_offset(color, width, dash.0, dash.1, cap, join) else {
        return;
    };
    if let Some(path) = pb.finish() {
        surface.set_fill(None);
        surface.set_stroke(Some(stroke));
        surface.draw_path(&path);
    }
}

pub(super) fn stroke_line(
    surface: &mut Surface<'_>,
    p0: [f64; 2],
    p1: [f64; 2],
    color: Color,
    width: f64,
    dash: &[f64],
    cap: LineCap,
) {
    stroke_line_with_offset(surface, p0, p1, color, width, (dash, 0.0), cap);
}

pub(super) fn stroke_line_with_offset(
    surface: &mut Surface<'_>,
    p0: [f64; 2],
    p1: [f64; 2],
    color: Color,
    width: f64,
    dash: (&[f64], f64),
    cap: LineCap,
) {
    let [x0, y0] = p0;
    let [x1, y1] = p1;
    if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
        return;
    }
    let Some(stroke) = make_stroke_with_offset(color, width, dash.0, dash.1, cap, LineJoin::Miter)
    else {
        return;
    };
    let mut pb = PathBuilder::new();
    pb.move_to(x0 as f32, y0 as f32);
    pb.line_to(x1 as f32, y1 as f32);
    if let Some(path) = pb.finish() {
        surface.set_fill(None);
        surface.set_stroke(Some(stroke));
        surface.draw_path(&path);
    }
}

pub(super) struct PolylineStyle<'a> {
    pub(super) color: Color,
    pub(super) width: f64,
    pub(super) dash: &'a [f64],
    pub(super) dash_offset: f64,
    pub(super) cap: LineCap,
    pub(super) closed: bool,
}

pub(super) fn stroke_polyline(
    surface: &mut Surface<'_>,
    pts: &[[f64; 2]],
    color: Color,
    width: f64,
    dash: &[f64],
    closed: bool,
) {
    let cap = if dash.is_empty() {
        LineCap::Round
    } else {
        LineCap::Butt
    };
    stroke_polyline_styled(
        surface,
        pts,
        PolylineStyle {
            color,
            width,
            dash,
            dash_offset: 0.0,
            cap,
            closed,
        },
    );
}

pub(super) fn stroke_polyline_styled(
    surface: &mut Surface<'_>,
    pts: &[[f64; 2]],
    style: PolylineStyle<'_>,
) {
    if pts.len() < 2 {
        return;
    }
    let Some(stroke) = make_stroke_with_offset(
        style.color,
        style.width,
        style.dash,
        style.dash_offset,
        style.cap,
        LineJoin::Round,
    ) else {
        return;
    };
    let mut pb = PathBuilder::new();
    let mut started = false;
    for p in pts {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if !started {
            pb.move_to(p[0] as f32, p[1] as f32);
            started = true;
        } else {
            pb.line_to(p[0] as f32, p[1] as f32);
        }
    }
    if !started {
        return;
    }
    if style.closed {
        pb.close();
    }
    if let Some(path) = pb.finish() {
        surface.set_fill(None);
        surface.set_stroke(Some(stroke));
        surface.draw_path(&path);
    }
}

pub(super) fn build_polygon_path(pts: &[[f64; 2]]) -> Option<Path> {
    if pts.len() < 3 {
        return None;
    }
    let mut pb = PathBuilder::new();
    let mut count = 0usize;
    for p in pts {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if count == 0 {
            pb.move_to(p[0] as f32, p[1] as f32);
        } else {
            pb.line_to(p[0] as f32, p[1] as f32);
        }
        count += 1;
    }
    if count < 3 {
        return None;
    }
    pb.close();
    pb.finish()
}

#[inline]
pub(super) fn push_polygon_to_builder(pb: &mut PathBuilder, pts: &[[f64; 2]]) {
    let mut count = 0usize;
    for p in pts {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if count == 0 {
            pb.move_to(p[0] as f32, p[1] as f32);
        } else {
            pb.line_to(p[0] as f32, p[1] as f32);
        }
        count += 1;
    }
    if count >= 3 {
        pb.close();
    }
}

#[inline]
pub(super) fn push_polygon_tuples_to_builder(pb: &mut PathBuilder, pts: &[(f64, f64)]) {
    let mut count = 0usize;
    for &(x, y) in pts {
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        if count == 0 {
            pb.move_to(x as f32, y as f32);
        } else {
            pb.line_to(x as f32, y as f32);
        }
        count += 1;
    }
    if count >= 3 {
        pb.close();
    }
}

pub(super) fn stroke_polyline_tuples_styled(
    surface: &mut Surface<'_>,
    pts: &[(f64, f64)],
    style: PolylineStyle<'_>,
) {
    if pts.len() < 2 {
        return;
    }
    let Some(stroke) = make_stroke_with_offset(
        style.color,
        style.width,
        style.dash,
        style.dash_offset,
        style.cap,
        LineJoin::Round,
    ) else {
        return;
    };
    let mut pb = PathBuilder::new();
    let mut started = false;
    for &(x, y) in pts {
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        if !started {
            pb.move_to(x as f32, y as f32);
            started = true;
        } else {
            pb.line_to(x as f32, y as f32);
        }
    }
    if !started {
        return;
    }
    if style.closed {
        pb.close();
    }
    if let Some(path) = pb.finish() {
        surface.set_fill(None);
        surface.set_stroke(Some(stroke));
        surface.draw_path(&path);
    }
}

pub(super) fn fill_stroke_polygon(
    surface: &mut Surface<'_>,
    pts: &[[f64; 2]],
    fill: Option<Color>,
    stroke: Option<(Color, f64)>,
) {
    let f = fill.filter(|c| c.a > 0.0).map(make_fill);
    let s = stroke.and_then(|(c, w)| make_stroke(c, w, &[], LineCap::Round, LineJoin::Round));
    if f.is_none() && s.is_none() {
        return;
    }
    let Some(path) = build_polygon_path(pts) else {
        return;
    };
    surface.set_fill(f);
    surface.set_stroke(s);
    surface.draw_path(&path);
}

pub(super) fn push_ellipse_path(pb: &mut PathBuilder, cx: f32, cy: f32, rx: f32, ry: f32) {
    const K: f32 = 0.552_284_8;
    let krx = K * rx;
    let kry = K * ry;
    pb.move_to(cx + rx, cy);
    pb.cubic_to(cx + rx, cy + kry, cx + krx, cy + ry, cx, cy + ry);
    pb.cubic_to(cx - krx, cy + ry, cx - rx, cy + kry, cx - rx, cy);
    pb.cubic_to(cx - rx, cy - kry, cx - krx, cy - ry, cx, cy - ry);
    pb.cubic_to(cx + krx, cy - ry, cx + rx, cy - kry, cx + rx, cy);
    pb.close();
}

#[inline]
pub(super) fn push_circle_path(pb: &mut PathBuilder, cx: f32, cy: f32, r: f32) {
    push_ellipse_path(pb, cx, cy, r, r);
}

pub(super) fn build_circle_path(cx: f64, cy: f64, r: f64) -> Option<Path> {
    if !cx.is_finite() || !cy.is_finite() || !r.is_finite() || r <= 0.0 {
        return None;
    }
    let mut pb = PathBuilder::new();
    push_circle_path(&mut pb, cx as f32, cy as f32, r as f32);
    pb.finish()
}

pub(super) fn fill_stroke_ellipse(
    surface: &mut Surface<'_>,
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    fill: Option<Color>,
    stroke: Option<(Color, f64)>,
) {
    if !cx.is_finite()
        || !cy.is_finite()
        || !rx.is_finite()
        || !ry.is_finite()
        || rx <= 0.0
        || ry <= 0.0
    {
        return;
    }
    let f = fill.filter(|c| c.a > 0.0).map(make_fill);
    let s = stroke.and_then(|(c, w)| make_stroke(c, w, &[], LineCap::Round, LineJoin::Round));
    if f.is_none() && s.is_none() {
        return;
    }
    let mut pb = PathBuilder::new();
    push_ellipse_path(&mut pb, cx as f32, cy as f32, rx as f32, ry as f32);
    if let Some(path) = pb.finish() {
        surface.set_fill(f);
        surface.set_stroke(s);
        surface.draw_path(&path);
    }
}

pub(super) fn with_path_clip<F>(
    surface: &mut Surface<'_>,
    path: Option<&Path>,
    f: F,
) -> Result<(), PdfError>
where
    F: FnOnce(&mut Surface<'_>) -> Result<(), PdfError>,
{
    if let Some(p) = path {
        surface.push_clip_path(p, &FillRule::NonZero);
        let res = f(surface);
        surface.pop();
        res
    } else {
        f(surface)
    }
}

pub(super) fn with_rect_clip<F>(surface: &mut Surface<'_>, rect: Rect, f: F) -> Result<(), PdfError>
where
    F: FnOnce(&mut Surface<'_>) -> Result<(), PdfError>,
{
    let path = krect(rect).and_then(|kr| {
        let mut pb = PathBuilder::new();
        pb.push_rect(kr);
        pb.finish()
    });
    with_path_clip(surface, path.as_ref(), f)
}

pub(super) fn resolve_colormap(spec: &FigureSpec, name: &str, fallback: &str) -> Colormap {
    spec.resolve_colormap(name)
        .or_else(|_| spec.resolve_colormap(fallback))
        .or_else(|_| Colormap::by_name("Fire"))
        .unwrap_or_else(|_| Colormap::from_stops("Fire", &[Color::BLACK, Color::WHITE]))
}

pub(super) fn draw_annotation(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    ann: &AnnotationSpec,
    x: f64,
    y: f64,
    theme: &Theme,
) {
    let active_fonts = ann
        .font_family
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|fam| crate::font::load_fonts_for_family(fam).ok())
        .unwrap_or(fonts);
    draw_annotation_styled(
        surface,
        active_fonts,
        &StyledAnnotation {
            text: &ann.text,
            pos: [x, y],
            font_size: ann.font_size.unwrap_or(theme.font_size),
            weight: ann.font_weight,
            italic: ann.italic,
            color: ann.color.unwrap_or(theme.label_color),
            align: ann.align,
            valign: ann.valign,
            linespacing: ann.linespacing,
            rotation_deg: ann.rotation_deg,
            border_color: ann.border_color,
            border_width: ann.border_width,
            bbox_facecolor: ann.bbox_facecolor,
            bbox_edgecolor: ann.bbox_edgecolor,
            bbox_pad: ann.bbox_pad,
            bbox_radius_pt: ann.bbox_radius_pt,
            bbox_linewidth: ann.bbox_linewidth,
            axes_linewidth: theme.axes_linewidth,
        },
    );
}

pub(super) fn finite_minmax(vals: &[f64]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in vals {
        if v.is_finite() {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        (0.0, 1.0)
    } else if (hi - lo).abs() < 1e-15 {
        (lo - 0.5, hi + 0.5)
    } else {
        (lo, hi)
    }
}

pub(super) fn draw_arrowhead(
    surface: &mut Surface<'_>,
    p_tail: [f64; 2],
    p_tip: [f64; 2],
    color: Color,
    head_length: f64,
    head_width: f64,
    max_len_frac: f64,
) -> Option<[f64; 2]> {
    let dx = p_tip[0] - p_tail[0];
    let dy = p_tip[1] - p_tail[1];
    let len = dx.hypot(dy);
    if !len.is_finite() || len < 1e-3 {
        return None;
    }
    let ux = dx / len;
    let uy = dy / len;
    let nx = -uy;
    let ny = ux;
    let hl = head_length.min(len * max_len_frac);
    let base = [p_tip[0] - ux * hl, p_tip[1] - uy * hl];
    let head_poly = [
        p_tip,
        [
            base[0] + nx * 0.5 * head_width,
            base[1] + ny * 0.5 * head_width,
        ],
        [
            base[0] - nx * 0.5 * head_width,
            base[1] - ny * 0.5 * head_width,
        ],
    ];
    fill_stroke_polygon(surface, &head_poly, Some(color), None);
    Some(base)
}
