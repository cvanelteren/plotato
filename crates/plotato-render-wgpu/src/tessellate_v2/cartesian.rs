//! 2D geometry helpers (ear-clip, circles, arrows), patches, twin axes, and extended 2D series.

use std::f64::consts::TAU;

use plotato_core::{
    AxesSpec, ColorNorm, FigureSpec, PatchSpec, Side, compute_hexbin, compute_streamlines,
};
use plotato_layout::{Rect, TwinAxisLayout, resolve_spine_coord};
use plotato_style::{
    Color, FontWeight, HatchPattern, MarkerShape, TextAlign, TextVAlign, Theme, TickDirection,
    clip_arrow_tail_to_text_bbox_styled_for_mode,
};

use crate::WgpuError;
use crate::context::{MarkerInstance, marker_shape_id};
use crate::tessellate::{
    DataMapper2D, MeshBuilder2D, SceneBuilder, color_to_arr, push_positioned_label, resolve_cmap,
    resolve_vmin_vmax, tick_endpoints,
};
use crate::tessellate_v3::{
    effective_hatch, push_hatch_polygon, push_hatch_rect, resolve_hatch_color,
};
use crate::text::TextLabel;

/// Ear-clipping polygon triangulation supporting arbitrary simple concave polygons.
pub(crate) fn push_polygon_ear_clip(b2: &mut MeshBuilder2D, pts: &[(f64, f64)], col: [f32; 4]) {
    if pts.len() < 3 || col[3] <= 0.0 {
        return;
    }
    let mut clean: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    for &(x, y) in pts {
        if !x.is_finite() || !y.is_finite() {
            return;
        }
        if let Some(&(px, py)) = clean.last()
            && (x - px).hypot(y - py) < 1e-7
        {
            continue;
        }
        clean.push((x, y));
    }
    if clean.len() >= 2
        && let (Some(&first), Some(&last)) = (clean.first(), clean.last())
        && (first.0 - last.0).hypot(first.1 - last.1) < 1e-7
    {
        clean.pop();
    }
    if clean.len() < 3 {
        return;
    }
    if clean.len() == 3 {
        b2.push_convex_poly(&clean, col);
        return;
    }

    // Compute signed area; normalize so positive orientation corresponds to cross > 0.
    let mut signed_area2 = 0.0_f64;
    for i in 0..clean.len() {
        let a = clean[i];
        let b = clean[(i + 1) % clean.len()];
        signed_area2 += a.0 * b.1 - b.0 * a.1;
    }
    if signed_area2.abs() < 1e-12 {
        return;
    }
    if signed_area2 < 0.0 {
        clean.reverse();
    }

    let base = b2.verts.len() as u32;
    for &(px, py) in &clean {
        b2.push_vert(px, py, col);
    }

    let mut rem: Vec<usize> = (0..clean.len()).collect();
    let mut guard = clean.len() * clean.len() + 16;

    while rem.len() > 3 && guard > 0 {
        guard -= 1;
        let m = rem.len();
        let mut clipped = false;

        for i in 0..m {
            let i_prev = rem[(i + m - 1) % m];
            let i_curr = rem[i];
            let i_next = rem[(i + 1) % m];

            let a = clean[i_prev];
            let b = clean[i_curr];
            let c = clean[i_next];

            let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
            if cross <= 1e-11 {
                continue;
            }

            let mut contains_other = false;
            for (k, &idx) in rem.iter().enumerate() {
                if idx == i_prev || idx == i_curr || idx == i_next {
                    continue;
                }
                let _ = k;
                if point_in_triangle_2d(clean[idx], a, b, c) {
                    contains_other = true;
                    break;
                }
            }
            if !contains_other {
                b2.push_tri(
                    base + i_prev as u32,
                    base + i_curr as u32,
                    base + i_next as u32,
                );
                rem.remove(i);
                clipped = true;
                break;
            }
        }

        if !clipped {
            // Degenerate/self-touching fallback: clip sharpest positive angle.
            let mut best_i = None;
            let mut best_cross = f64::NEG_INFINITY;
            for i in 0..m {
                let a = clean[rem[(i + m - 1) % m]];
                let b = clean[rem[i]];
                let c = clean[rem[(i + 1) % m]];
                let cross = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
                if cross > best_cross {
                    best_cross = cross;
                    best_i = Some(i);
                }
            }
            if let Some(i) = best_i {
                let i_prev = rem[(i + m - 1) % m];
                let i_curr = rem[i];
                let i_next = rem[(i + 1) % m];
                b2.push_tri(
                    base + i_prev as u32,
                    base + i_curr as u32,
                    base + i_next as u32,
                );
                rem.remove(i);
            } else {
                break;
            }
        }
    }

    if rem.len() == 3 {
        b2.push_tri(
            base + rem[0] as u32,
            base + rem[1] as u32,
            base + rem[2] as u32,
        );
    }
}

#[inline]
fn point_in_triangle_2d(p: (f64, f64), a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> bool {
    let c1 = (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0);
    let c2 = (c.0 - b.0) * (p.1 - b.1) - (c.1 - b.1) * (p.0 - b.0);
    let c3 = (a.0 - c.0) * (p.1 - c.1) - (a.1 - c.1) * (p.0 - c.0);
    c1 >= -1e-9 && c2 >= -1e-9 && c3 >= -1e-9
}

#[inline]
pub(crate) fn push_circle_fill(
    b2: &mut MeshBuilder2D,
    cx: f64,
    cy: f64,
    r: f64,
    segs: usize,
    col: [f32; 4],
) {
    if !cx.is_finite() || !cy.is_finite() || !r.is_finite() || r <= 0.0 || col[3] <= 0.0 {
        return;
    }
    let segs = segs.max(8);
    let center = b2.push_vert(cx, cy, col);
    let first = b2.verts.len() as u32;
    for s in 0..segs {
        let ang = (s as f64 / segs as f64) * TAU;
        let (sin_a, cos_a) = ang.sin_cos();
        b2.push_vert(cx + r * cos_a, cy + r * sin_a, col);
    }
    for s in 0..segs {
        let next = (s + 1) % segs;
        b2.push_tri(center, first + s as u32, first + next as u32);
    }
}

#[inline]
pub(crate) fn push_circle_outline(
    b2: &mut MeshBuilder2D,
    cx: f64,
    cy: f64,
    r: f64,
    segs: usize,
    lw: f64,
    col: [f32; 4],
) {
    if !cx.is_finite()
        || !cy.is_finite()
        || !r.is_finite()
        || r <= 0.0
        || !lw.is_finite()
        || lw <= 0.0
        || col[3] <= 0.0
    {
        return;
    }
    let segs = segs.max(12);
    let r_in = (r - 0.5 * lw).max(0.0);
    let r_out = r + 0.5 * lw;
    let base = b2.verts.len() as u32;
    for s in 0..segs {
        let ang = (s as f64 / segs as f64) * TAU;
        let (sin_a, cos_a) = ang.sin_cos();
        b2.push_vert(cx + r_in * cos_a, cy + r_in * sin_a, col);
        b2.push_vert(cx + r_out * cos_a, cy + r_out * sin_a, col);
    }
    for s in 0..segs {
        let next = (s + 1) % segs;
        let i0 = base + (s as u32) * 2;
        let o0 = i0 + 1;
        let i1 = base + (next as u32) * 2;
        let o1 = i1 + 1;
        b2.push_tri(i0, o0, o1);
        b2.push_tri(i0, o1, i1);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn push_arrow_2d(
    b2: &mut MeshBuilder2D,
    sx: f64,
    sy: f64,
    tx: f64,
    ty: f64,
    lw: f64,
    head_length: f64,
    head_width: f64,
    col: [f32; 4],
) {
    push_arrow_2d_with_clipped_tail(b2, sx, sy, sx, sy, tx, ty, lw, head_length, head_width, col);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn push_arrow_2d_with_clipped_tail(
    b2: &mut MeshBuilder2D,
    sx: f64,
    sy: f64,
    csx: f64,
    csy: f64,
    tx: f64,
    ty: f64,
    lw: f64,
    head_length: f64,
    head_width: f64,
    col: [f32; 4],
) {
    if col[3] <= 0.0 || !sx.is_finite() || !sy.is_finite() || !tx.is_finite() || !ty.is_finite() {
        return;
    }
    let dx = tx - sx;
    let dy = ty - sy;
    let len = dx.hypot(dy);
    if !len.is_finite() || len < 1e-4 {
        return;
    }
    let ux = dx / len;
    let uy = dy / len;
    let px = -uy;
    let py = ux;

    let eff_hl = if head_length.is_finite() {
        let base = head_length.max(1.5);
        if lw > 0.0 { base.min(len * 0.7) } else { base }
    } else if lw > 0.0 {
        4.5_f64.min(len * 0.7)
    } else {
        4.5
    };
    let eff_hw = if head_width.is_finite() {
        head_width.max(1.0)
    } else {
        3.0
    };
    let hw = 0.5 * eff_hw;
    let ex = tx - ux * eff_hl;
    let ey = ty - uy * eff_hl;

    if lw > 0.0 {
        let max_move = (len - eff_hl).max(0.0);
        let moved = (csx - sx).hypot(csy - sy);
        let (tail_x, tail_y) = if moved < max_move {
            (csx, csy)
        } else {
            (ex, ey)
        };
        if (ex - tail_x).hypot(ey - tail_y) > 0.25 {
            b2.push_line_segment(tail_x, tail_y, ex, ey, lw, col);
        }
    }
    let head = [
        (tx, ty),
        (ex + px * hw, ey + py * hw),
        (ex - px * hw, ey - py * hw),
    ];
    b2.push_convex_poly(&head, col);
}

#[allow(dead_code)]
pub(crate) fn tessellate_single_ref_line_2d(
    sb: &mut SceneBuilder<'_>,
    patch: &PatchSpec,
    mapper: &DataMapper2D<'_>,
) {
    let pb = mapper.plot_box;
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
        _ => {}
    }
}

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

pub(crate) fn tessellate_twin_x_chrome(
    sb: &mut SceneBuilder<'_>,
    pb: Rect,
    tx: &AxesSpec,
    tl: &TwinAxisLayout,
    twin_mapper: &DataMapper2D<'_>,
) {
    let theme = sb.theme;
    let side = tl.side.unwrap_or(Side::Right);
    let is_left = side == Side::Left;
    let spine_x = tl
        .spine_pos_pt
        .unwrap_or_else(|| resolve_spine_coord(pb, side, &tx.config.spine_offsets));
    let spines = tx.config.spines;
    let draw_spine = spines
        .map(|s| if is_left { s.left } else { s.right })
        .unwrap_or(true);
    let y_accent = tx.config.y_color;
    let side_spine_ov = if is_left {
        tx.config.spine_color_left
    } else {
        tx.config.spine_color_right
    };
    let edge_c = side_spine_ov.or(y_accent).unwrap_or(theme.axes_edgecolor);
    let edge_col = color_to_arr(edge_c, 1.0);
    let edge_lw = theme.axes_linewidth;
    let hw = 0.5 * edge_lw;
    if draw_spine && edge_lw > 0.0 && edge_col[3] > 0.0 {
        sb.b2.push_line_segment(
            spine_x,
            pb.y - hw,
            spine_x,
            pb.bottom() + hw,
            edge_lw,
            edge_col,
        );
    }

    let tick_dir = tx.config.tick_dir_y.unwrap_or(theme.tick_direction);
    let major_len = tx
        .config
        .ytick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let major_w = tx
        .config
        .ytick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let minor_len = if let Some(v) = tx.config.ytick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if tx.config.ytick_len_pt.is_some() {
        major_len * 0.6
    } else {
        theme.tick_minor_size
    };
    let minor_w = if tx.config.ytick_width_pt.is_some() {
        (major_w * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let tick_out = match tick_dir {
        TickDirection::Out | TickDirection::InOut => major_len,
        TickDirection::In => 0.0,
    };
    let tick_c = tx
        .config
        .tick_color_y
        .or(y_accent)
        .unwrap_or(theme.tick_color);
    let minor_tick_c = tx.config.tick_minor_color_y.unwrap_or(tick_c);
    let tick_lbl_c = tx
        .config
        .tick_label_color_y
        .or(y_accent)
        .unwrap_or(theme.tick_color);
    let tick_col = color_to_arr(tick_c, 1.0);
    let minor_tick_col = color_to_arr(minor_tick_c, 1.0);
    let tick_fs = tx
        .config
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let positive_outward = !is_left;

    for t in &tl.ticks.major {
        let py = twin_mapper.map_y(t.value);
        if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
            continue;
        }
        if major_len > 0.0 && major_w > 0.0 {
            let (x1, x2) = tick_endpoints(spine_x, major_len, tick_dir, positive_outward);
            sb.b2.push_line_segment(x1, py, x2, py, major_w, tick_col);
        }

        if !t.label.is_empty() {
            let rot_y = if tx.config.tick_rotation_y.is_finite() {
                -tx.config.tick_rotation_y
            } else {
                0.0
            };
            let (_, th) = plotato_style::estimate_text_size(&t.label, tick_fs, false);
            let sin_t = rot_y.to_radians().sin().abs();
            let (label_x, align) = if is_left {
                if (rot_y.abs() - 90.0).abs() < 1.0 {
                    (
                        spine_x - tick_out - theme.tick_major_pad - 0.5 * th,
                        TextAlign::Center,
                    )
                } else {
                    (
                        spine_x - tick_out - theme.tick_major_pad - 0.5 * th * sin_t,
                        TextAlign::Right,
                    )
                }
            } else if (rot_y.abs() - 90.0).abs() < 1.0 {
                (
                    spine_x + tick_out + theme.tick_major_pad + 0.5 * th,
                    TextAlign::Center,
                )
            } else {
                (
                    spine_x + tick_out + theme.tick_major_pad + 0.5 * th * sin_t,
                    TextAlign::Left,
                )
            };
            sb.labels.push(TextLabel {
                text: t.label.clone(),
                x_pt: label_x,
                y_pt: py,
                font_size_pt: tick_fs,
                weight: FontWeight::Normal,
                color: tick_lbl_c,
                align,
                rotation_deg: rot_y,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
            });
        }
    }

    if tx.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible)
        && minor_len > 0.0
        && minor_w > 0.0
    {
        for &mv in &tl.ticks.minor {
            let py = twin_mapper.map_y(mv);
            if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                continue;
            }
            let (x1, x2) = tick_endpoints(spine_x, minor_len, tick_dir, positive_outward);
            sb.b2
                .push_line_segment(x1, py, x2, py, minor_w, minor_tick_col);
        }
    }

    if let Some(lbl) = &tl.label {
        push_positioned_label(&mut sb.labels, lbl);
    }
}

pub(crate) fn tessellate_twin_y_chrome(
    sb: &mut SceneBuilder<'_>,
    pb: Rect,
    ty: &AxesSpec,
    tl: &TwinAxisLayout,
    twin_mapper: &DataMapper2D<'_>,
) {
    let theme = sb.theme;
    let side = tl.side.unwrap_or(Side::Top);
    let is_bottom = side == Side::Bottom;
    let spine_y = tl
        .spine_pos_pt
        .unwrap_or_else(|| resolve_spine_coord(pb, side, &ty.config.spine_offsets));
    let spines = ty.config.spines;
    let draw_spine = spines
        .map(|s| if is_bottom { s.bottom } else { s.top })
        .unwrap_or(true);
    let x_accent = ty.config.x_color;
    let side_spine_ov = if is_bottom {
        ty.config.spine_color_bottom
    } else {
        ty.config.spine_color_top
    };
    let edge_c = side_spine_ov.or(x_accent).unwrap_or(theme.axes_edgecolor);
    let edge_col = color_to_arr(edge_c, 1.0);
    let edge_lw = theme.axes_linewidth;
    let hw = 0.5 * edge_lw;
    if draw_spine && edge_lw > 0.0 && edge_col[3] > 0.0 {
        sb.b2.push_line_segment(
            pb.x - hw,
            spine_y,
            pb.right() + hw,
            spine_y,
            edge_lw,
            edge_col,
        );
    }

    let tick_dir = ty.config.tick_dir_x.unwrap_or(theme.tick_direction);
    let major_len = ty
        .config
        .xtick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let major_w = ty
        .config
        .xtick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let minor_len = if let Some(v) = ty.config.xtick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if ty.config.xtick_len_pt.is_some() {
        major_len * 0.6
    } else {
        theme.tick_minor_size
    };
    let minor_w = if ty.config.xtick_width_pt.is_some() {
        (major_w * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let tick_out = match tick_dir {
        TickDirection::Out | TickDirection::InOut => major_len,
        TickDirection::In => 0.0,
    };
    let tick_c = ty
        .config
        .tick_color_x
        .or(x_accent)
        .unwrap_or(theme.tick_color);
    let minor_tick_c = ty.config.tick_minor_color_x.unwrap_or(tick_c);
    let tick_lbl_c = ty
        .config
        .tick_label_color_x
        .or(x_accent)
        .unwrap_or(theme.tick_color);
    let tick_col = color_to_arr(tick_c, 1.0);
    let minor_tick_col = color_to_arr(minor_tick_c, 1.0);
    let tick_fs = ty
        .config
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let positive_outward = is_bottom;

    for t in &tl.ticks.major {
        let px = twin_mapper.map_x(t.value);
        if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
            continue;
        }
        if major_len > 0.0 && major_w > 0.0 {
            let (y1, y2) = tick_endpoints(spine_y, major_len, tick_dir, positive_outward);
            sb.b2.push_line_segment(px, y1, px, y2, major_w, tick_col);
        }

        if !t.label.is_empty() {
            let rot_x = if ty.config.tick_rotation_x.is_finite() {
                -ty.config.tick_rotation_x
            } else {
                0.0
            };
            let (_, th) = plotato_style::estimate_text_size(&t.label, tick_fs, false);
            let cos_t = rot_x.to_radians().cos().abs();
            let (y_pt, align) = if is_bottom {
                let ay = spine_y + tick_out + theme.tick_major_pad + 0.5 * th * cos_t;
                let aln = if rot_x > 1e-6 {
                    TextAlign::Left
                } else if rot_x < -1e-6 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                (ay, aln)
            } else {
                let ay = spine_y - tick_out - theme.tick_major_pad - 0.5 * th * cos_t;
                let aln = if rot_x > 1e-6 {
                    TextAlign::Right
                } else if rot_x < -1e-6 {
                    TextAlign::Left
                } else {
                    TextAlign::Center
                };
                (ay, aln)
            };
            sb.labels.push(TextLabel {
                text: t.label.clone(),
                x_pt: px,
                y_pt,
                font_size_pt: tick_fs,
                weight: FontWeight::Normal,
                color: tick_lbl_c,
                align,
                rotation_deg: rot_x,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
            });
        }
    }

    if ty.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible)
        && minor_len > 0.0
        && minor_w > 0.0
    {
        for &mv in &tl.ticks.minor {
            let px = twin_mapper.map_x(mv);
            if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                continue;
            }
            let (y1, y2) = tick_endpoints(spine_y, minor_len, tick_dir, positive_outward);
            sb.b2
                .push_line_segment(px, y1, px, y2, minor_w, minor_tick_col);
        }
    }

    if let Some(lbl) = &tl.label {
        push_positioned_label(&mut sb.labels, lbl);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_hexbin(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    gridsize: usize,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    norm: &ColorNorm,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    let cells = compute_hexbin(x, y, gridsize);
    if cells.is_empty() {
        return Ok(());
    }
    let cmap = resolve_cmap(spec, colormap);
    let counts: Vec<f64> = cells.iter().map(|c| c.count as f64).collect();
    let (lo, hi) = resolve_vmin_vmax(&counts, vmin, vmax);

    for cell in &cells {
        let t = norm.normalize(cell.count as f64, lo, hi);
        let col = color_to_arr(cmap.sample(t), alpha);
        if col[3] <= 0.0 {
            continue;
        }
        let mut pts = [(0.0, 0.0); 6];
        let mut ok = true;
        for (k, &[vx, vy]) in cell.vertices.iter().enumerate() {
            if let Some(mp) = mapper.map_point(vx, vy) {
                pts[k] = mp;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            b2.push_convex_poly(&pts, col);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_stem(
    sb: &mut SceneBuilder<'_>,
    x: &[f64],
    y: &[f64],
    baseline: f64,
    line_color: Color,
    marker_color: Color,
    linewidth: f64,
    markersize: f64,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) {
    let n = x.len().min(y.len());
    if n == 0 {
        return;
    }
    let lcol = color_to_arr(line_color, alpha);
    let lw = if linewidth.is_finite() && linewidth > 0.0 {
        linewidth
    } else {
        1.0
    };

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    for i in 0..n {
        if x[i].is_finite() && y[i].is_finite() {
            min_x = min_x.min(x[i]);
            max_x = max_x.max(x[i]);
            if let (Some((bx, by)), Some((px, py))) = (
                mapper.map_point(x[i], baseline),
                mapper.map_point(x[i], y[i]),
            ) {
                sb.b2.push_line_segment(bx, by, px, py, lw, lcol);
            }
        }
    }

    if min_x.is_finite()
        && max_x.is_finite()
        && let (Some((bx0, by0)), Some((bx1, by1))) = (
            mapper.map_point(min_x, baseline),
            mapper.map_point(max_x, baseline),
        )
    {
        let base_col = color_to_arr(line_color, alpha * 0.75);
        sb.b2
            .push_line_segment(bx0, by0, bx1, by1, (lw * 0.85).max(0.6), base_col);
    }

    if markersize > 0.0 {
        if sb.options.instanced_markers
            && let Some(shape_id) = marker_shape_id(MarkerShape::Circle)
        {
            let inst_start = sb.marker_instances.len() as u32;
            let fill = color_to_arr(marker_color, alpha);
            let rad = (0.5 * markersize) as f32;
            for i in 0..n {
                if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                    sb.marker_instances.push(MarkerInstance {
                        cx: px as f32,
                        cy: py as f32,
                        radius: rad,
                        shape_id,
                        fill_color: fill,
                        edge_color: [0.0; 4],
                        edge_width: 0.0,
                    });
                }
            }
            let inst_end = sb.marker_instances.len() as u32;
            sb.push_marker_instances(Some(mapper.plot_box), inst_start, inst_end);
        } else {
            for i in 0..n {
                if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                    sb.b2.push_marker(
                        MarkerShape::Circle,
                        px,
                        py,
                        markersize,
                        marker_color,
                        None,
                        0.0,
                        alpha,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_pie(
    sb: &mut SceneBuilder<'_>,
    values: &[f64],
    labels: &[String],
    colors: &[Color],
    explode: &[f64],
    start_angle_deg: f64,
    show_pct: bool,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) {
    let total: f64 = values
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum();
    if !total.is_finite() || total <= 0.0 {
        return;
    }

    let Some((cx, cy)) = mapper.map_point(0.0, 0.0) else {
        return;
    };
    let rx = (mapper.map_x(1.0) - mapper.map_x(0.0)).abs();
    let ry = (mapper.map_y(1.0) - mapper.map_y(0.0)).abs();
    let pie_r = rx.min(ry);
    if !pie_r.is_finite() || pie_r <= 1.0 {
        return;
    }

    let theme = sb.theme;
    let border_col = color_to_arr(theme.axes_facecolor, 1.0);
    let mut angle = if start_angle_deg.is_finite() {
        start_angle_deg.to_radians()
    } else {
        0.0
    };

    for (i, &val) in values.iter().enumerate() {
        if !val.is_finite() || val <= 0.0 {
            continue;
        }
        let frac = val / total;
        let sweep = frac * TAU;
        let mid_angle = angle + 0.5 * sweep;
        let exp = explode
            .get(i)
            .copied()
            .filter(|e| e.is_finite())
            .unwrap_or(0.0);
        let (mid_sin, mid_cos) = mid_angle.sin_cos();
        let wcx = cx + exp * pie_r * mid_cos;
        let wcy = cy - exp * pie_r * mid_sin;

        let wedge_color = colors
            .get(i)
            .copied()
            .unwrap_or_else(|| theme.cycle.color_at(i));
        let fill_col = color_to_arr(wedge_color, alpha);

        let segs = ((sweep / 0.08).ceil() as usize).clamp(4, 64);
        let center_v = sb.b2.push_vert(wcx, wcy, fill_col);
        let first_v = sb.b2.verts.len() as u32;
        let mut border_pts = Vec::with_capacity(segs + 3);
        border_pts.push((wcx, wcy));
        for s in 0..=segs {
            let a = angle + sweep * (s as f64 / segs as f64);
            let (sa, ca) = a.sin_cos();
            let px = wcx + pie_r * ca;
            let py = wcy - pie_r * sa;
            sb.b2.push_vert(px, py, fill_col);
            border_pts.push((px, py));
        }
        for s in 0..segs as u32 {
            sb.b2.push_tri(center_v, first_v + s, first_v + s + 1);
        }
        border_pts.push((wcx, wcy));
        if values.len() > 1 {
            sb.b2
                .push_solid_polyline(&border_pts, theme.patch_linewidth.max(0.7), border_col);
        }

        if show_pct && frac >= 0.02 {
            let pr = 0.62 * pie_r;
            let lum = 0.2126 * wedge_color.r + 0.7152 * wedge_color.g + 0.0722 * wedge_color.b;
            let txt_col = if lum < 0.45 {
                Color::WHITE
            } else {
                theme.label_color
            };
            sb.labels.push(TextLabel {
                text: format!("{:.1}%", frac * 100.0),
                x_pt: wcx + pr * mid_cos,
                y_pt: wcy - pr * mid_sin,
                font_size_pt: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: txt_col,
                align: TextAlign::Center,
                rotation_deg: 0.0,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
            });
        }

        if let Some(lbl) = labels.get(i).filter(|s| !s.is_empty()) {
            let lr = 1.12 * pie_r;
            let align = if mid_cos > 0.2 {
                TextAlign::Left
            } else if mid_cos < -0.2 {
                TextAlign::Right
            } else {
                TextAlign::Center
            };
            sb.labels.push(TextLabel {
                text: lbl.clone(),
                x_pt: wcx + lr * mid_cos,
                y_pt: wcy - lr * mid_sin,
                font_size_pt: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align,
                rotation_deg: 0.0,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
            });
        }

        angle += sweep;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_streamplot(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    u: &[f64],
    v: &[f64],
    nrows: usize,
    ncols: usize,
    density: f64,
    color: Option<Color>,
    colormap: Option<&str>,
    linewidth: f64,
    arrow_size: f64,
    alpha: f32,
    vmin: Option<f64>,
    vmax: Option<f64>,
    linewidth_range: Option<(f64, f64)>,
    linewidth_field: Option<&[f64]>,
    norm: &ColorNorm,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) -> Result<(), WgpuError> {
    let streamlines = compute_streamlines(x, y, u, v, nrows, ncols, density);
    if streamlines.is_empty() {
        return Ok(());
    }

    let cmap = colormap.map(|name| resolve_cmap(spec, name));
    let (sp_lo, sp_hi) = if cmap.is_some() || linewidth_range.is_some() {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for sl in &streamlines {
            for &s in &sl.speeds {
                if s.is_finite() {
                    lo = lo.min(s);
                    hi = hi.max(s);
                }
            }
        }
        let dlo = if lo.is_finite() { lo } else { 0.0 };
        let dhi = if hi.is_finite() { hi } else { 1.0 };
        (
            vmin.filter(|v| v.is_finite()).unwrap_or(dlo),
            vmax.filter(|v| v.is_finite()).unwrap_or(dhi),
        )
    } else {
        (0.0, 1.0)
    };

    let base_color = color.unwrap_or_else(|| theme.cycle.color_at(0));
    let base_lw = if linewidth.is_finite() {
        linewidth.max(0.6)
    } else {
        1.0
    };
    let vary_lw = linewidth_range.is_some() || linewidth_field.is_some();
    let draw_arrows = arrow_size.is_finite() && arrow_size > 0.0;
    let head_len = if draw_arrows {
        let scaled = if arrow_size <= 2.5 {
            arrow_size * 5.2
        } else {
            arrow_size * 0.75
        };
        scaled.clamp(3.6, 6.5)
    } else {
        0.0
    };
    let head_w = head_len * 0.62;

    let mut mapped_pts = Vec::with_capacity(64);
    let mut mapped_speeds = Vec::with_capacity(64);
    let mut mapped_widths = Vec::with_capacity(64);
    for sl in &streamlines {
        if sl.points.len() < 2 {
            continue;
        }
        mapped_pts.clear();
        mapped_speeds.clear();
        mapped_widths.clear();
        for (idx, &[px, py]) in sl.points.iter().enumerate() {
            if let Some(mp) = mapper.map_point(px, py) {
                mapped_pts.push(mp);
                mapped_speeds.push(sl.speeds.get(idx).copied().unwrap_or(0.0));
                let flw = linewidth_field.and_then(|f| {
                    plotato_core::sample_regular_grid_2d(x, y, f, nrows, ncols, px, py)
                });
                mapped_widths.push(flw);
            }
        }
        if mapped_pts.len() < 2 {
            continue;
        }

        if cmap.is_some() || vary_lw {
            for seg_idx in 0..(mapped_pts.len() - 1) {
                let p0 = mapped_pts[seg_idx];
                let p1 = mapped_pts[seg_idx + 1];
                let sp = 0.5 * (mapped_speeds[seg_idx] + mapped_speeds[seg_idx + 1]);
                let flw = match (mapped_widths[seg_idx], mapped_widths[seg_idx + 1]) {
                    (Some(a), Some(b)) => Some(0.5 * (a + b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                let seg_lw = plotato_core::resolve_stream_segment_linewidth(
                    sp,
                    flw,
                    base_lw,
                    linewidth_range,
                    sp_lo,
                    sp_hi,
                    norm,
                );
                let col = if let Some(ref cm) = cmap {
                    color_to_arr(cm.sample(norm.normalize(sp, sp_lo, sp_hi)), alpha)
                } else {
                    color_to_arr(base_color, alpha)
                };
                b2.push_line_segment(p0.0, p0.1, p1.0, p1.1, seg_lw, col);
            }
        } else {
            let col = color_to_arr(base_color, alpha);
            b2.push_solid_polyline(&mapped_pts, base_lw, col);
        }

        if !draw_arrows {
            continue;
        }

        let mut total_len = 0.0_f64;
        for seg in mapped_pts.windows(2) {
            total_len += (seg[1].0 - seg[0].0).hypot(seg[1].1 - seg[0].1);
        }
        if total_len < 12.0 {
            continue;
        }

        // Draw one crisp small arrowhead centered at the arc-length midpoint of the streamline.
        let half_len = 0.5 * total_len;
        let mut accum = 0.0_f64;
        for seg_idx in 0..(mapped_pts.len() - 1) {
            let p0 = mapped_pts[seg_idx];
            let p1 = mapped_pts[seg_idx + 1];
            let dx = p1.0 - p0.0;
            let dy = p1.1 - p0.1;
            let seg_len = dx.hypot(dy);
            if seg_len <= 1e-6 {
                continue;
            }
            if accum + seg_len >= half_len || seg_idx == mapped_pts.len() - 2 {
                let t = ((half_len - accum) / seg_len).clamp(0.0, 1.0);
                let mx = p0.0 + dx * t;
                let my = p0.1 + dy * t;
                let ux = dx / seg_len;
                let uy = dy / seg_len;
                let px = -uy;
                let py = ux;
                let tip_x = mx + ux * (0.5 * head_len);
                let tip_y = my + uy * (0.5 * head_len);
                let base_x = tip_x - ux * head_len;
                let base_y = tip_y - uy * head_len;
                let hw = 0.5 * head_w;
                let arrow_col = if let Some(ref cm) = cmap {
                    let sp = (1.0 - t) * mapped_speeds[seg_idx] + t * mapped_speeds[seg_idx + 1];
                    color_to_arr(cm.sample(norm.normalize(sp, sp_lo, sp_hi)), alpha)
                } else {
                    color_to_arr(base_color, alpha)
                };
                let head = [
                    (tip_x, tip_y),
                    (base_x + px * hw, base_y + py * hw),
                    (base_x - px * hw, base_y - py * hw),
                ];
                b2.push_convex_poly(&head, arrow_col);
                break;
            }
            accum += seg_len;
        }
    }

    Ok(())
}
