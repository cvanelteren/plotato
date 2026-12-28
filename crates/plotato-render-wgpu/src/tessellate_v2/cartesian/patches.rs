//! Cartesian 2D reference and shape patch tessellation.

use std::f64::consts::TAU;

use plotato_core::PatchSpec;
use plotato_style::{
    FontWeight, HatchPattern, TextAlign, TextVAlign, clip_arrow_tail_to_text_bbox_styled_for_mode,
};

use super::polygons::{push_arrow_2d_with_clipped_tail, push_polygon_ear_clip};
use crate::tessellate::{DataMapper2D, SceneBuilder, color_to_arr};
use crate::tessellate_v3::{
    effective_hatch, push_hatch_polygon, push_hatch_rect, resolve_hatch_color,
};
use crate::text::TextLabel;

pub(crate) fn tessellate_span_reference_patches_2d(
    sb: &mut SceneBuilder<'_>,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    default_hatch: HatchPattern,
) {
    let refs: Vec<PatchSpec> = patches
        .iter()
        .filter(|p| {
            matches!(
                p,
                PatchSpec::HSpan { zorder: None, .. } | PatchSpec::VSpan { zorder: None, .. }
            )
        })
        .cloned()
        .collect();
    if !refs.is_empty() {
        tessellate_patches_2d(sb, &refs, mapper, default_hatch);
    }
}

pub(crate) fn tessellate_reference_patches_2d(
    sb: &mut SceneBuilder<'_>,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    default_hatch: HatchPattern,
) {
    let refs: Vec<PatchSpec> = patches
        .iter()
        .filter(|p| {
            matches!(
                p,
                PatchSpec::HSpan { zorder: None, .. }
                    | PatchSpec::VSpan { zorder: None, .. }
                    | PatchSpec::HLine { zorder: None, .. }
                    | PatchSpec::VLine { zorder: None, .. }
            )
        })
        .cloned()
        .collect();
    if !refs.is_empty() {
        tessellate_patches_2d(sb, &refs, mapper, default_hatch);
    }
}

pub(crate) fn tessellate_shape_patches_2d(
    sb: &mut SceneBuilder<'_>,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    default_hatch: HatchPattern,
) {
    let shapes: Vec<PatchSpec> = patches
        .iter()
        .filter(|p| p.zorder().is_none() && !p.is_reference())
        .cloned()
        .collect();
    if !shapes.is_empty() {
        tessellate_patches_2d(sb, &shapes, mapper, default_hatch);
    }
}

pub(crate) fn tessellate_patches_2d(
    sb: &mut SceneBuilder<'_>,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    default_hatch: HatchPattern,
) {
    let pb = mapper.plot_box;
    let theme = sb.theme;
    for patch in patches {
        match patch {
            PatchSpec::HLine {
                y,
                xmin_frac,
                xmax_frac,
                color,
                linewidth,
                linestyle,
                alpha,
                ..
            } => {
                let py = mapper.map_y(*y);
                let x0 = pb.x + xmin_frac * pb.width;
                let x1 = pb.x + xmax_frac * pb.width;
                if py.is_finite() && x0.is_finite() && x1.is_finite() {
                    sb.b2.push_polyline(
                        &[(x0, py), (x1, py)],
                        *linewidth,
                        *linestyle,
                        color_to_arr(*color, *alpha),
                    );
                }
            }
            PatchSpec::VLine {
                x,
                ymin_frac,
                ymax_frac,
                color,
                linewidth,
                linestyle,
                alpha,
                ..
            } => {
                let px = mapper.map_x(*x);
                let y0 = pb.y + (1.0 - ymin_frac) * pb.height;
                let y1 = pb.y + (1.0 - ymax_frac) * pb.height;
                if px.is_finite() && y0.is_finite() && y1.is_finite() {
                    sb.b2.push_polyline(
                        &[(px, y0), (px, y1)],
                        *linewidth,
                        *linestyle,
                        color_to_arr(*color, *alpha),
                    );
                }
            }
            PatchSpec::HSpan {
                ymin,
                ymax,
                xmin_frac,
                xmax_frac,
                color,
                alpha,
                edgecolor,
                linewidth,
                hatch,
                ..
            } => {
                let y0 = mapper.map_y(*ymin);
                let y1 = mapper.map_y(*ymax);
                let x0 = pb.x + xmin_frac * pb.width;
                let x1 = pb.x + xmax_frac * pb.width;
                if y0.is_finite() && y1.is_finite() && x0.is_finite() && x1.is_finite() {
                    let rx = x0.min(x1);
                    let ry = y0.min(y1);
                    let rw = (x1 - x0).abs();
                    let rh = (y1 - y0).abs();
                    sb.b2
                        .push_rect(rx, ry, rw, rh, color_to_arr(*color, *alpha));
                    let eff_h = effective_hatch(*hatch, default_hatch);
                    if !eff_h.is_none() {
                        let hcol = resolve_hatch_color(*color, *edgecolor, theme, *alpha);
                        push_hatch_rect(&mut sb.b2, rx, ry, rw, rh, eff_h, hcol);
                    }
                    let lw = linewidth.unwrap_or(theme.patch_linewidth);
                    if let Some(ec) = edgecolor
                        && ec.a > 0.0
                        && lw > 0.0
                    {
                        sb.b2
                            .push_rect_outline(rx, ry, rw, rh, lw, color_to_arr(*ec, *alpha));
                    }
                }
            }
            PatchSpec::VSpan {
                xmin,
                xmax,
                ymin_frac,
                ymax_frac,
                color,
                alpha,
                edgecolor,
                linewidth,
                hatch,
                ..
            } => {
                let x0 = mapper.map_x(*xmin);
                let x1 = mapper.map_x(*xmax);
                let y0 = pb.y + (1.0 - ymin_frac) * pb.height;
                let y1 = pb.y + (1.0 - ymax_frac) * pb.height;
                if x0.is_finite() && x1.is_finite() && y0.is_finite() && y1.is_finite() {
                    let rx = x0.min(x1);
                    let ry = y0.min(y1);
                    let rw = (x1 - x0).abs();
                    let rh = (y1 - y0).abs();
                    sb.b2
                        .push_rect(rx, ry, rw, rh, color_to_arr(*color, *alpha));
                    let eff_h = effective_hatch(*hatch, default_hatch);
                    if !eff_h.is_none() {
                        let hcol = resolve_hatch_color(*color, *edgecolor, theme, *alpha);
                        push_hatch_rect(&mut sb.b2, rx, ry, rw, rh, eff_h, hcol);
                    }
                    let lw = linewidth.unwrap_or(theme.patch_linewidth);
                    if let Some(ec) = edgecolor
                        && ec.a > 0.0
                        && lw > 0.0
                    {
                        sb.b2
                            .push_rect_outline(rx, ry, rw, rh, lw, color_to_arr(*ec, *alpha));
                    }
                }
            }
            PatchSpec::Rect {
                x,
                y,
                width,
                height,
                facecolor,
                edgecolor,
                edgewidth,
                alpha,
                hatch,
                ..
            } => {
                if let (Some((x0, y0)), Some((x1, y1))) = (
                    mapper.map_point(*x, *y),
                    mapper.map_point(*x + *width, *y + *height),
                ) {
                    let rx = x0.min(x1);
                    let ry = y0.min(y1);
                    let rw = (x1 - x0).abs();
                    let rh = (y1 - y0).abs();
                    sb.b2
                        .push_rect(rx, ry, rw, rh, color_to_arr(*facecolor, *alpha));
                    let eff_h = effective_hatch(*hatch, default_hatch);
                    if !eff_h.is_none() {
                        let hcol = resolve_hatch_color(*facecolor, *edgecolor, theme, *alpha);
                        push_hatch_rect(&mut sb.b2, rx, ry, rw, rh, eff_h, hcol);
                    }
                    if let Some(ec) = edgecolor
                        && *edgewidth > 0.0
                    {
                        sb.b2.push_rect_outline(
                            rx,
                            ry,
                            rw,
                            rh,
                            *edgewidth,
                            color_to_arr(*ec, *alpha),
                        );
                    }
                }
            }
            PatchSpec::Circle {
                cx,
                cy,
                radius,
                facecolor,
                edgecolor,
                edgewidth,
                alpha,
                hatch,
                ..
            } => {
                if !cx.is_finite() || !cy.is_finite() || !radius.is_finite() || *radius <= 0.0 {
                    continue;
                }
                let segs = 48usize;
                let mut pts = Vec::with_capacity(segs + 1);
                let mut ok = true;
                for s in 0..segs {
                    let ang = (s as f64 / segs as f64) * TAU;
                    let (sin_a, cos_a) = ang.sin_cos();
                    if let Some(p) = mapper.map_point(cx + radius * cos_a, cy + radius * sin_a) {
                        pts.push(p);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && pts.len() >= 3 {
                    push_polygon_ear_clip(&mut sb.b2, &pts, color_to_arr(*facecolor, *alpha));
                    let eff_h = effective_hatch(*hatch, default_hatch);
                    if !eff_h.is_none() {
                        let hcol = resolve_hatch_color(*facecolor, *edgecolor, theme, *alpha);
                        push_hatch_polygon(&mut sb.b2, &pts, eff_h, hcol);
                    }
                    if let Some(ec) = edgecolor
                        && *edgewidth > 0.0
                    {
                        pts.push(pts[0]);
                        sb.b2
                            .push_solid_polyline(&pts, *edgewidth, color_to_arr(*ec, *alpha));
                    }
                }
            }
            PatchSpec::Polygon {
                points,
                facecolor,
                edgecolor,
                edgewidth,
                alpha,
                hatch,
                ..
            } => {
                let mut pts = Vec::with_capacity(points.len() + 1);
                let mut ok = true;
                for &[px, py] in points {
                    if let Some(mp) = mapper.map_point(px, py) {
                        pts.push(mp);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && pts.len() >= 3 {
                    push_polygon_ear_clip(&mut sb.b2, &pts, color_to_arr(*facecolor, *alpha));
                    let eff_h = effective_hatch(*hatch, default_hatch);
                    if !eff_h.is_none() {
                        let hcol = resolve_hatch_color(*facecolor, *edgecolor, theme, *alpha);
                        push_hatch_polygon(&mut sb.b2, &pts, eff_h, hcol);
                    }
                    if let Some(ec) = edgecolor
                        && *edgewidth > 0.0
                    {
                        pts.push(pts[0]);
                        sb.b2
                            .push_solid_polyline(&pts, *edgewidth, color_to_arr(*ec, *alpha));
                    }
                }
            }
            PatchSpec::Arrow {
                x,
                y,
                xytext,
                text,
                color,
                linewidth,
                head_length,
                head_width,
                font_size,
                clip_text,
                clip_ha,
                clip_va,
                clip_pad_pt,
                clip_rotation_deg,
                clip_bold,
                clip_italic,
                clip_linespacing,
                ..
            } => {
                if let (Some((tx, ty)), Some((sx, sy))) = (
                    mapper.map_point(*x, *y),
                    mapper.map_point(xytext[0], xytext[1]),
                ) {
                    let (mut csx, mut csy) = (sx, sy);
                    if *linewidth > 0.0
                        && let Some(ctext) = clip_text
                            .as_deref()
                            .or(text.as_deref())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                    {
                        let dx = tx - sx;
                        let eff_ha = clip_ha.unwrap_or_else(|| {
                            if clip_text.is_none() {
                                if dx > 2.0 {
                                    TextAlign::Right
                                } else if dx < -2.0 {
                                    TextAlign::Left
                                } else {
                                    TextAlign::Center
                                }
                            } else {
                                TextAlign::Left
                            }
                        });
                        let eff_va = clip_va.unwrap_or(TextVAlign::Center);
                        let eff_pad = clip_pad_pt.map(|p| p + 1.5).unwrap_or(2.5);
                        let font_stack = theme.font_family_stack();
                        (csx, csy) = clip_arrow_tail_to_text_bbox_styled_for_mode(
                            sx,
                            sy,
                            tx,
                            ty,
                            ctext,
                            font_size.unwrap_or(theme.font_size),
                            *clip_bold,
                            *clip_italic,
                            *clip_linespacing,
                            clip_rotation_deg.unwrap_or(0.0),
                            eff_ha,
                            eff_va,
                            eff_pad,
                            font_stack.as_ref(),
                            crate::text::active_wgpu_text_mode().into(),
                        );
                    }
                    push_arrow_2d_with_clipped_tail(
                        &mut sb.b2,
                        sx,
                        sy,
                        csx,
                        csy,
                        tx,
                        ty,
                        *linewidth,
                        *head_length,
                        *head_width,
                        color_to_arr(*color, 1.0),
                    );
                    if let Some(txt) = text.as_deref().filter(|s| !s.is_empty()) {
                        let dx = sx - tx;
                        let (align, x_off) = if dx > 2.0 {
                            (TextAlign::Left, 2.5)
                        } else if dx < -2.0 {
                            (TextAlign::Right, -2.5)
                        } else {
                            (TextAlign::Center, 0.0)
                        };
                        let y_off = if dx.abs() <= 2.0 {
                            if sy < ty { -6.0 } else { 6.0 }
                        } else {
                            0.0
                        };
                        sb.labels.push(TextLabel {
                            text: txt.to_string(),
                            x_pt: sx + x_off,
                            y_pt: sy + y_off,
                            font_size_pt: font_size.unwrap_or(theme.font_size),
                            weight: FontWeight::Normal,
                            color: *color,
                            align,
                            rotation_deg: 0.0,
                            border_color: None,
                            border_width_pt: 0.0,
                            bbox: None,
                            linespacing: None,
                            italic: false,
                        });
                    }
                }
            }
        }
    }
}
