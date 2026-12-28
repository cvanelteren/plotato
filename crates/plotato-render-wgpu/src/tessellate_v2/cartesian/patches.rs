//! Cartesian 2D reference and shape patch tessellation.

use std::f64::consts::TAU;

use plotato_core::PatchSpec;
use plotato_core::marks::{MarkSink, ShapeStyle, StrokeJoin, effective_hatch, lower_patch};
use plotato_style::{
    FontWeight, HatchPattern, TextAlign, TextVAlign, clip_arrow_tail_to_text_bbox_styled_for_mode,
};

use super::polygons::push_arrow_2d_with_clipped_tail;
use crate::tessellate::{DataMapper2D, MeshSink, SceneBuilder, color_to_arr};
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
    let theme = sb.theme;
    for patch in patches {
        if let PatchSpec::Circle {
            cx,
            cy,
            radius,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            hatch,
            ..
        } = patch
        {
            if !cx.is_finite() || !cy.is_finite() || !radius.is_finite() || *radius <= 0.0 {
                continue;
            }
            const SEGS: usize = 48;
            let mut pts = Vec::with_capacity(SEGS);
            let mut ok = true;
            for s in 0..SEGS {
                let ang = (s as f64 / SEGS as f64) * TAU;
                let (sin_a, cos_a) = ang.sin_cos();
                if let Some(p) = mapper.map_point(cx + radius * cos_a, cy + radius * sin_a) {
                    pts.push(p);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                let mut sink = MeshSink {
                    b2: &mut sb.b2,
                    mapper,
                    theme,
                };
                sink.polygon(
                    &pts,
                    ShapeStyle::new(
                        *facecolor,
                        edgecolor.map(|c| (c, *edgewidth)),
                        *alpha,
                        effective_hatch(*hatch, default_hatch),
                    ),
                    StrokeJoin::Default,
                );
            }
            continue;
        }
        {
            let mut sink = MeshSink {
                b2: &mut sb.b2,
                mapper,
                theme,
            };
            if lower_patch(patch, default_hatch, theme, &mut sink) {
                continue;
            }
        }
        if let PatchSpec::Arrow {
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
        } = patch
            && let (Some((tx, ty)), Some((sx, sy))) = (
                mapper.map_point(*x, *y),
                mapper.map_point(xytext[0], xytext[1]),
            )
        {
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
