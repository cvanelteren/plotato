//! Styled PDF annotation rendering with optional bounding box, halo stroke, and rotation.

use krilla::color::rgb;
use krilla::geom::{PathBuilder, Rect as KRect, Transform};
use krilla::num::NormalizedF32;
use krilla::paint::{Fill, FillRule, LineCap, LineJoin, Stroke};
use krilla::surface::Surface;
use plotato_style::{
    Color, DEFAULT_LINESPACING, FontWeight, TextAlign, TextVAlign,
    layout_mathtext_with_linespacing_styled, valign_center_y_with_linespacing,
};

use super::render::{draw_math_runs_line, draw_rich_mathtext_pdf};
use super::{FontPack, pdf_has_rich_mathtext, pdf_parse_lines};

/// Parameters for drawing a styled annotation with optional bbox, halo stroke, and rotation.
pub(crate) struct StyledAnnotation<'a> {
    pub(crate) text: &'a str,
    pub(crate) pos: [f64; 2],
    pub(crate) font_size: f64,
    pub(crate) weight: FontWeight,
    pub(crate) italic: bool,
    pub(crate) color: Color,
    pub(crate) align: TextAlign,
    pub(crate) valign: TextVAlign,
    pub(crate) linespacing: Option<f64>,
    pub(crate) rotation_deg: f64,
    pub(crate) border_color: Option<Color>,
    pub(crate) border_width: f64,
    pub(crate) bbox_facecolor: Option<Color>,
    pub(crate) bbox_edgecolor: Option<Color>,
    pub(crate) bbox_pad: f64,
    pub(crate) bbox_radius_pt: Option<f64>,
    pub(crate) bbox_linewidth: Option<f64>,
    pub(crate) axes_linewidth: f64,
}

/// Compute the PDF canvas rotation transform for a text annotation at `(x, y)`.
///
/// Uses the same sign convention as SVG `transform="rotate(deg, x, y)"`, WGPU text rendering,
/// and [`super::draw_text_anchored`].
pub(crate) fn annotation_rotation_transform(
    rotation_deg: f64,
    x: f64,
    y: f64,
) -> Option<Transform> {
    if rotation_deg.is_finite() && rotation_deg.abs() > 1e-4 {
        Some(Transform::from_rotate_at(
            rotation_deg as f32,
            x as f32,
            y as f32,
        ))
    } else {
        None
    }
}

/// Draw an annotation with optional bbox background/border, text halo stroke, and rotation.
pub(crate) fn draw_annotation_styled(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    ann: &StyledAnnotation<'_>,
) {
    let [x, y] = ann.pos;
    let lines = pdf_parse_lines(ann.text);
    if lines.is_empty()
        || !x.is_finite()
        || !y.is_finite()
        || !ann.font_size.is_finite()
        || ann.font_size <= 0.0
    {
        return;
    }

    let n_lines = lines.len().max(1);
    let ls = ann
        .linespacing
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(DEFAULT_LINESPACING);
    let line_height = ann.font_size * ls;
    let total_offset = (n_lines.saturating_sub(1) as f64) * 0.5 * line_height;
    let cy = valign_center_y_with_linespacing(y, ann.valign, ann.font_size, n_lines, ls);
    let rich_layout = if pdf_has_rich_mathtext(ann.text) {
        Some(layout_mathtext_with_linespacing_styled(
            ann.text,
            ann.font_size,
            ann.weight == FontWeight::Bold,
            ann.italic,
            ls,
            &fonts.family_spec,
        ))
    } else {
        None
    };
    let max_w = if let Some(rl) = &rich_layout {
        rl.width_pt
    } else {
        lines
            .iter()
            .map(|line| {
                fonts.measure_runs_width_styled(line, ann.font_size, ann.weight, ann.italic)
            })
            .fold(0.0_f64, f64::max)
    };
    let total_h_box = if let Some(rl) = &rich_layout {
        rl.height_pt
    } else {
        (n_lines as f64) * line_height
    };

    let rotated = if let Some(tf) = annotation_rotation_transform(ann.rotation_deg, x, y) {
        surface.push_transform(&tf);
        true
    } else {
        false
    };

    // Optional bounding box around annotation text
    if ann.bbox_facecolor.is_some() || ann.bbox_edgecolor.is_some() {
        let pad = if ann.bbox_pad.is_finite() && ann.bbox_pad >= 0.0 {
            ann.bbox_pad
        } else {
            0.0
        };
        let total_h = total_h_box;
        let bx = match ann.align {
            TextAlign::Left => x,
            TextAlign::Center => x - 0.5 * max_w,
            TextAlign::Right => x - max_w,
        } - pad;
        let by = cy - 0.5 * total_h - pad;
        let bw = (max_w + 2.0 * pad).max(0.0);
        let bh = (total_h + 2.0 * pad).max(0.0);
        if let Some(kr) = KRect::from_xywh(bx as f32, by as f32, bw as f32, bh as f32) {
            let mut pb = PathBuilder::new();
            let rad = ann
                .bbox_radius_pt
                .filter(|v| v.is_finite() && *v > 0.0)
                .map(|v| v.min(0.5 * bw.min(bh)))
                .unwrap_or(0.0);
            if rad > 0.0 {
                let x0 = bx as f32;
                let y0 = by as f32;
                let x1 = (bx + bw) as f32;
                let y1 = (by + bh) as f32;
                let r = rad as f32;
                let c = r * 0.5522848_f32;
                pb.move_to(x0 + r, y0);
                pb.line_to(x1 - r, y0);
                pb.cubic_to(x1 - r + c, y0, x1, y0 + r - c, x1, y0 + r);
                pb.line_to(x1, y1 - r);
                pb.cubic_to(x1, y1 - r + c, x1 - r + c, y1, x1 - r, y1);
                pb.line_to(x0 + r, y1);
                pb.cubic_to(x0 + r - c, y1, x0, y1 - r + c, x0, y1 - r);
                pb.line_to(x0, y0 + r);
                pb.cubic_to(x0, y0 + r - c, x0 + r - c, y0, x0 + r, y0);
                pb.close();
            } else {
                pb.push_rect(kr);
            }
            if let Some(path) = pb.finish() {
                let fill = ann.bbox_facecolor.filter(|c| c.a > 0.0).map(|c| {
                    let [r8, g8, b8, _] = c.to_rgba8();
                    Fill {
                        paint: rgb::Color::new(r8, g8, b8).into(),
                        opacity: NormalizedF32::new(c.a.clamp(0.0, 1.0))
                            .unwrap_or(NormalizedF32::ONE),
                        rule: FillRule::NonZero,
                    }
                });
                let eff_bbox_lw = ann
                    .bbox_linewidth
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .unwrap_or_else(|| ann.axes_linewidth.max(0.6));
                let stroke = if eff_bbox_lw > 0.0 {
                    ann.bbox_edgecolor.filter(|c| c.a > 0.0).map(|c| {
                        let [r8, g8, b8, _] = c.to_rgba8();
                        Stroke {
                            paint: rgb::Color::new(r8, g8, b8).into(),
                            width: eff_bbox_lw as f32,
                            miter_limit: 10.0,
                            line_cap: LineCap::Square,
                            line_join: LineJoin::Miter,
                            opacity: NormalizedF32::new(c.a.clamp(0.0, 1.0))
                                .unwrap_or(NormalizedF32::ONE),
                            dash: None,
                        }
                    })
                } else {
                    None
                };
                if fill.is_some() || stroke.is_some() {
                    surface.set_fill(fill);
                    surface.set_stroke(stroke);
                    surface.draw_path(&path);
                }
            }
        }
    }

    if let Some(rl) = &rich_layout {
        let halo = ann.border_color.map(|bc| (bc, ann.border_width));
        draw_rich_mathtext_pdf(surface, fonts, rl, [x, cy], ann.align, ann.color, halo);
        if rotated {
            surface.pop();
        }
        return;
    }

    let draw_lines = |surface: &mut Surface<'_>| {
        for (idx, line) in lines.iter().enumerate() {
            if line.is_empty() {
                continue;
            }
            let w = fonts.measure_runs_width_styled(line, ann.font_size, ann.weight, ann.italic);
            let start_x = match ann.align {
                TextAlign::Left => x,
                TextAlign::Center => x - 0.5 * w,
                TextAlign::Right => x - w,
            };
            let line_center_y = cy - total_offset + idx as f64 * line_height;
            let baseline_y = line_center_y + 0.34 * ann.font_size;
            draw_math_runs_line(
                surface,
                fonts,
                line,
                [start_x, baseline_y],
                ann.font_size,
                ann.weight,
                ann.italic,
            );
        }
    };

    // Optional text border / halo stroke behind text fill
    if let Some(bc) = ann.border_color
        && bc.a > 0.0
        && ann.border_width.is_finite()
        && ann.border_width > 0.0
    {
        let [r8, g8, b8, _] = bc.to_rgba8();
        surface.set_fill(None);
        surface.set_stroke(Some(Stroke {
            paint: rgb::Color::new(r8, g8, b8).into(),
            width: ann.border_width as f32,
            miter_limit: 10.0,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            opacity: NormalizedF32::new(bc.a.clamp(0.0, 1.0)).unwrap_or(NormalizedF32::ONE),
            dash: None,
        }));
        draw_lines(surface);
    }

    if ann.color.a > 0.0 {
        let [r8, g8, b8, _] = ann.color.to_rgba8();
        surface.set_stroke(None);
        surface.set_fill(Some(Fill {
            paint: rgb::Color::new(r8, g8, b8).into(),
            opacity: NormalizedF32::new(ann.color.a.clamp(0.0, 1.0)).unwrap_or(NormalizedF32::ONE),
            rule: FillRule::NonZero,
        }));
        draw_lines(surface);
    }

    if rotated {
        surface.pop();
    }
}
