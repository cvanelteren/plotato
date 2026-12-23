//! v0.2.0 GPU tessellation extensions: Polar, Geo, Globe3D, Twin axes, Patches,
//! Ear-clipping triangulation, HexBin, Stem, Pie, and StreamPlot.

use std::collections::HashSet;
use std::f64::consts::TAU;

use glam::Vec3;
use plotato_core::{
    AxesSpec, Camera3D, ColorNorm, ColorbarExtend, FigureSpec, GeoProjection, PatchSpec, ScaleKind,
    SeriesSpec, Side, compute_contours, compute_hexbin, compute_streamlines, compute_ticks,
    compute_tricontours, delaunay_triangulate,
};
use plotato_geo::{
    build_globe_mesh, geo_tick_labels, graticule_lines_shifted, lonlat_to_sphere3d,
    project_lonlat_shifted, project_polyline_lonlat_shifted, projection_bounds,
    projection_extent_boundary, projection_extent_bounds, world_borders, world_coastlines,
    world_innerborders, world_lakes, world_rivers,
};
use plotato_layout::{AxesLayout, Rect, TwinAxisLayout, resolve_spine_coord};
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, TextVAlign, Theme,
    TickDirection, clip_arrow_tail_to_text_bbox_styled_for_mode, estimate_text_size,
};

use crate::WgpuError;
use crate::context::{MarkerInstance, marker_shape_id};
use crate::scene::{DrawBatchGlobe, SceneItem};
use crate::tessellate::{
    DataMapper2D, Mapper3D, MeshBuilder2D, SceneBuilder, clip_tri_to_band_stack, color_to_arr,
    push_positioned_label, resolve_cmap, resolve_vmin_vmax, series_zorder, tessellate_geo_raster,
    tessellate_mesh_3d, tessellate_scatter_3d, tessellate_surface_3d, tick_endpoints,
};
use crate::tessellate_v3::{
    effective_hatch, orthographic_clip_polygon, orthographic_clip_polyline, push_hatch_polygon,
    push_hatch_rect, resolve_hatch_color,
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
fn push_arrow_2d(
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
fn push_arrow_2d_with_clipped_tail(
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
            let (label_x, align) = if is_left {
                (spine_x - tick_out - theme.tick_major_pad, TextAlign::Right)
            } else {
                (spine_x + tick_out + theme.tick_major_pad, TextAlign::Left)
            };
            sb.labels.push(TextLabel {
                text: t.label.clone(),
                x_pt: label_x,
                y_pt: py,
                font_size_pt: tick_fs,
                weight: FontWeight::Normal,
                color: tick_lbl_c,
                align,
                rotation_deg: tx.config.tick_rotation_y,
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
            let (_, th) = plotato_style::estimate_text_size(&t.label, tick_fs, false);
            let y_pt = if is_bottom {
                spine_y + tick_out + theme.tick_major_pad + 0.5 * th
            } else {
                spine_y - tick_out - theme.tick_major_pad - 0.5 * th
            };
            sb.labels.push(TextLabel {
                text: t.label.clone(),
                x_pt: px,
                y_pt,
                font_size_pt: tick_fs,
                weight: FontWeight::Normal,
                color: tick_lbl_c,
                align: TextAlign::Center,
                rotation_deg: ty.config.tick_rotation_x,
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
    norm: &ColorNorm,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) -> Result<(), WgpuError> {
    let streamlines = compute_streamlines(x, y, u, v, nrows, ncols, density);
    if streamlines.is_empty() {
        return Ok(());
    }

    let cmap = match (color, colormap) {
        (None, Some(name)) => Some(resolve_cmap(spec, name)),
        _ => None,
    };
    let (sp_lo, sp_hi) = if cmap.is_some() {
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
        if !lo.is_finite() || !hi.is_finite() {
            (0.0, 1.0)
        } else {
            (lo, hi)
        }
    } else {
        (0.0, 1.0)
    };

    let base_color = color.unwrap_or_else(|| theme.cycle.color_at(0));
    let lw = if linewidth.is_finite() {
        linewidth.max(0.6)
    } else {
        1.0
    };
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
    for sl in &streamlines {
        if sl.points.len() < 2 {
            continue;
        }
        mapped_pts.clear();
        mapped_speeds.clear();
        for (idx, &[px, py]) in sl.points.iter().enumerate() {
            if let Some(mp) = mapper.map_point(px, py) {
                mapped_pts.push(mp);
                mapped_speeds.push(sl.speeds.get(idx).copied().unwrap_or(0.0));
            }
        }
        if mapped_pts.len() < 2 {
            continue;
        }

        if let Some(ref cm) = cmap {
            for seg_idx in 0..(mapped_pts.len() - 1) {
                let p0 = mapped_pts[seg_idx];
                let p1 = mapped_pts[seg_idx + 1];
                let sp = 0.5 * (mapped_speeds[seg_idx] + mapped_speeds[seg_idx + 1]);
                let col = color_to_arr(cm.sample(norm.normalize(sp, sp_lo, sp_hi)), alpha);
                b2.push_line_segment(p0.0, p0.1, p1.0, p1.1, lw, col);
            }
        } else {
            let col = color_to_arr(base_color, alpha);
            b2.push_solid_polyline(&mapped_pts, lw, col);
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

/// Polar axes mapper `(theta_rad, r) -> (px, py)`.
pub(crate) struct PolarMapper {
    pub cx: f64,
    pub cy: f64,
    pub outer_r: f64,
    pub inner_r: f64,
    pub r_origin: f64,
    pub r_min: f64,
    pub r_max: f64,
    pub r_span: f64,
    pub r_scale_log: bool,
    pub theta0_rad: f64,
    pub theta_dir: f64,
}

impl PolarMapper {
    pub(crate) fn from_axes(plot_box: Rect, y_bounds: (f64, f64), ax: &AxesSpec) -> Self {
        let polar = &ax.config.polar;
        let cx = plot_box.center_x();
        let cy = plot_box.center_y();
        let outer_r = 0.5 * plot_box.width.min(plot_box.height) * 0.80;
        let r_max = y_bounds.1;
        let mut r_min = y_bounds.0;
        let r_scale_log = polar.r_scale_log || matches!(ax.config.yscale, ScaleKind::Log { .. });
        if r_scale_log && r_min <= 0.0 {
            let mut min_pos = f64::INFINITY;
            for s in &ax.series {
                let scan = |vals: &[f64], acc: &mut f64| {
                    for &v in vals {
                        if v.is_finite() && v > 0.0 {
                            *acc = acc.min(v);
                        }
                    }
                };
                match s {
                    SeriesSpec::Line { y, .. }
                    | SeriesSpec::Scatter { y, .. }
                    | SeriesSpec::ErrorBar { y, .. }
                    | SeriesSpec::Stem { y, .. }
                    | SeriesSpec::Contour { y, .. }
                    | SeriesSpec::Quiver { y, .. } => {
                        scan(y, &mut min_pos);
                    }
                    SeriesSpec::FillBetween { y1, y2, .. } => {
                        scan(y1, &mut min_pos);
                        scan(y2, &mut min_pos);
                    }
                    SeriesSpec::Bar {
                        heights, bottoms, ..
                    } => {
                        for i in 0..heights.len() {
                            let b = bottoms
                                .as_deref()
                                .and_then(|bs| bs.get(i).copied())
                                .unwrap_or(0.0);
                            if b.is_finite() && b > 0.0 {
                                min_pos = min_pos.min(b);
                            }
                            let top = b + heights[i];
                            if top.is_finite() && top > 0.0 {
                                min_pos = min_pos.min(top);
                            }
                        }
                    }
                    _ => {}
                }
            }
            let fallback = if min_pos.is_finite() {
                min_pos
            } else {
                (r_max.abs() * 1e-2).max(1e-6)
            };
            r_min = fallback.min(r_max * 0.5).max(1e-12);
        }
        let r_origin = match polar.r0.filter(|v| v.is_finite()) {
            Some(r0_val) if r0_val < r_min && (!r_scale_log || r0_val > 0.0) => r0_val,
            _ => r_min,
        };
        let r_span = if r_scale_log {
            (r_max.max(r_origin * (1.0 + 1e-9)).ln() - r_origin.ln()).max(1e-12)
        } else {
            (r_max - r_origin).max(1e-12)
        };
        let inner_r = if r_origin < r_min {
            let frac = if r_scale_log {
                (r_min.ln() - r_origin.ln()) / r_span
            } else {
                (r_min - r_origin) / r_span
            };
            frac.clamp(0.0, 0.92) * outer_r
        } else {
            0.0
        };
        let theta0_rad = if polar.theta0_deg.is_finite() {
            polar.theta0_deg.to_radians()
        } else {
            0.0
        };
        let theta_dir = if polar.theta_dir.is_finite() && polar.theta_dir < 0.0 {
            -1.0
        } else {
            1.0
        };
        Self {
            cx,
            cy,
            outer_r,
            inner_r,
            r_origin,
            r_min,
            r_max,
            r_span,
            r_scale_log,
            theta0_rad,
            theta_dir,
        }
    }

    #[inline]
    pub(crate) fn display_angle(&self, theta_rad: f64) -> f64 {
        self.theta0_rad + self.theta_dir * theta_rad
    }

    #[inline]
    pub(crate) fn r_to_px(&self, r: f64) -> Option<f64> {
        if !r.is_finite() || self.outer_r <= 0.0 {
            return None;
        }
        let rad_pt = if self.r_scale_log {
            if r <= 0.0 {
                return None;
            }
            ((r.ln() - self.r_origin.ln()) / self.r_span) * self.outer_r
        } else {
            ((r - self.r_origin) / self.r_span) * self.outer_r
        };
        if rad_pt.is_finite() {
            Some(rad_pt)
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn map_polar(&self, theta_rad: f64, r: f64) -> Option<(f64, f64)> {
        if !theta_rad.is_finite() {
            return None;
        }
        let rad_pt = self.r_to_px(r)?;
        if rad_pt < self.inner_r - 1e-6 {
            return None;
        }
        let rad_pt = rad_pt.max(0.0);
        let ang = self.display_angle(theta_rad);
        let (sin_t, cos_t) = ang.sin_cos();
        Some((self.cx + rad_pt * cos_t, self.cy - rad_pt * sin_t))
    }
}

fn push_polar_arc(
    b2: &mut MeshBuilder2D,
    cx: f64,
    cy: f64,
    r_pt: f64,
    ang_start: f64,
    ang_end: f64,
    segs: usize,
    lw: f64,
    col: [f32; 4],
) {
    if !r_pt.is_finite() || r_pt <= 0.25 || lw <= 0.0 || col[3] <= 0.0 {
        return;
    }
    let segs = segs.max(8);
    let mut pts = Vec::with_capacity(segs + 1);
    for i in 0..=segs {
        let a = ang_start + (ang_end - ang_start) * (i as f64 / segs as f64);
        let (sa, ca) = a.sin_cos();
        pts.push((cx + r_pt * ca, cy - r_pt * sa));
    }
    b2.push_solid_polyline(&pts, lw, col);
}

#[allow(clippy::too_many_arguments)]
fn push_polar_sector_fill(
    b2: &mut MeshBuilder2D,
    cx: f64,
    cy: f64,
    inner_r: f64,
    outer_r: f64,
    ang_start: f64,
    ang_end: f64,
    segs: usize,
    col: [f32; 4],
) {
    if outer_r <= inner_r || outer_r <= 0.5 || col[3] <= 0.0 {
        return;
    }
    let segs = segs.max(8);
    if inner_r <= 0.5 {
        let center_v = b2.push_vert(cx, cy, col);
        let first_v = b2.verts.len() as u32;
        for i in 0..=segs {
            let a = ang_start + (ang_end - ang_start) * (i as f64 / segs as f64);
            let (sa, ca) = a.sin_cos();
            b2.push_vert(cx + outer_r * ca, cy - outer_r * sa, col);
        }
        let reverse_wind = ang_end < ang_start;
        for i in 0..segs as u32 {
            if reverse_wind {
                b2.push_tri(center_v, first_v + i + 1, first_v + i);
            } else {
                b2.push_tri(center_v, first_v + i, first_v + i + 1);
            }
        }
    } else {
        let mut prev_in = None;
        let mut prev_out = None;
        for i in 0..=segs {
            let a = ang_start + (ang_end - ang_start) * (i as f64 / segs as f64);
            let (sa, ca) = a.sin_cos();
            let p_in = (cx + inner_r * ca, cy - inner_r * sa);
            let p_out = (cx + outer_r * ca, cy - outer_r * sa);
            if let (Some(pi), Some(po)) = (prev_in, prev_out) {
                b2.push_quad(pi, po, p_out, p_in, col);
            }
            prev_in = Some(p_in);
            prev_out = Some(p_out);
        }
    }
}

#[inline]
fn theta_in_sector(theta_rad: f64, th_lo_rad: f64, th_hi_rad: f64) -> bool {
    if !theta_rad.is_finite() {
        return false;
    }
    if th_hi_rad - th_lo_rad >= TAU - 1e-5 {
        return true;
    }
    let eps = 1e-6;
    if theta_rad >= th_lo_rad - eps && theta_rad <= th_hi_rad + eps {
        return true;
    }
    let shift = ((th_lo_rad - theta_rad) / TAU).ceil() * TAU;
    let wrapped = theta_rad + shift;
    wrapped >= th_lo_rad - eps && wrapped <= th_hi_rad + eps
}

pub(crate) fn tessellate_axes_polar(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let theme = sb.theme;
    let polar = &ax.config.polar;
    let pm = PolarMapper::from_axes(pb, al.y_bounds, ax);

    let (th_lo_deg, th_hi_deg, is_full_circle) = match polar.thetalim {
        Some((a, b)) if a.is_finite() && b.is_finite() && (b - a).abs() > 1e-6 => {
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            let full = (hi - lo) >= 360.0 - 1e-5;
            (lo, hi, full)
        }
        _ => (0.0, 360.0, true),
    };
    let th_lo_rad = th_lo_deg.to_radians();
    let th_hi_rad = th_hi_deg.to_radians();
    let ang_lo = pm.display_angle(th_lo_rad);
    let ang_hi = pm.display_angle(th_hi_rad);

    sb.begin_2d(Some(pb));
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    if is_full_circle && pm.inner_r <= 0.5 {
        push_circle_fill(
            &mut sb.b2,
            pm.cx,
            pm.cy,
            pm.outer_r,
            72,
            color_to_arr(bg, 1.0),
        );
    } else {
        push_polar_sector_fill(
            &mut sb.b2,
            pm.cx,
            pm.cy,
            pm.inner_r,
            pm.outer_r,
            ang_lo,
            ang_hi,
            72,
            color_to_arr(bg, 1.0),
        );
    }

    let r_ticks = if pm.r_scale_log
        && ax.config.yticks.is_none()
        && !matches!(ax.config.yscale, ScaleKind::Log { .. })
    {
        compute_ticks(pm.r_min, pm.r_max, &ScaleKind::Log { base: 10.0 }, 5).major
    } else {
        al.y_ticks.major.clone()
    };

    // Circular/sector grid rings + radial spokes
    let show_grid = ax.config.grid_x.unwrap_or(true) || ax.config.grid_y.unwrap_or(true);
    let grid_col = color_to_arr(theme.grid_color, theme.grid_alpha.max(0.15));
    let grid_lw = theme.grid_linewidth.max(0.5);
    let step_deg = polar
        .theta_step_deg
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(45.0);
    let spoke_k_min = (th_lo_deg / step_deg).ceil() as i32;
    let spoke_k_max = (th_hi_deg / step_deg).floor() as i32;

    if show_grid {
        let mut rings: Vec<f64> = r_ticks
            .iter()
            .filter_map(|t| {
                if t.value > pm.r_min + 1e-12 && t.value <= pm.r_max + 1e-9 {
                    Some(t.value)
                } else {
                    None
                }
            })
            .collect();
        if rings.is_empty() {
            let vis_span = if pm.r_scale_log {
                (pm.r_max.max(pm.r_min * (1.0 + 1e-9)).ln() - pm.r_min.ln()).max(1e-12)
            } else {
                (pm.r_max - pm.r_min).max(1e-12)
            };
            for k in 1..=4 {
                let frac = k as f64 / 4.0;
                let rv = if pm.r_scale_log {
                    (pm.r_min.ln() + vis_span * frac).exp()
                } else {
                    pm.r_min + vis_span * frac
                };
                rings.push(rv);
            }
        }
        for &rv in &rings {
            if rv < pm.r_min - 1e-9 || rv > pm.r_max + 1e-9 {
                continue;
            }
            if let Some(rr) = pm.r_to_px(rv)
                && rr > pm.inner_r + 0.5
                && rr < pm.outer_r - 0.5
            {
                if is_full_circle {
                    push_circle_outline(&mut sb.b2, pm.cx, pm.cy, rr, 64, grid_lw, grid_col);
                } else {
                    push_polar_arc(
                        &mut sb.b2, pm.cx, pm.cy, rr, ang_lo, ang_hi, 48, grid_lw, grid_col,
                    );
                }
            }
        }
        for k in spoke_k_min..=spoke_k_max {
            let deg = k as f64 * step_deg;
            if is_full_circle && (deg - th_hi_deg).abs() < 1e-6 {
                continue;
            }
            let ang = pm.display_angle(deg.to_radians());
            let (sa, ca) = ang.sin_cos();
            sb.b2.push_line_segment(
                pm.cx + pm.inner_r * ca,
                pm.cy - pm.inner_r * sa,
                pm.cx + pm.outer_r * ca,
                pm.cy - pm.outer_r * sa,
                grid_lw,
                grid_col,
            );
        }
    }

    // Polar-transformed series sorted by zorder
    let mut order: Vec<usize> = (0..ax.series.len()).collect();
    order.sort_by_key(|&i| series_zorder(&ax.series[i]));
    let norm = &ax.config.color_norm;

    for idx in order {
        match &ax.series[idx] {
            SeriesSpec::Line {
                x,
                y,
                color,
                linewidth,
                linestyle,
                marker,
                markersize,
                markerfacecolor,
                markeredgecolor,
                markeredgewidth,
                alpha,
                ..
            } => {
                let n = x.len().min(y.len());
                let lcol = color_to_arr(*color, *alpha);
                if *linestyle != LineStyle::None && *linewidth > 0.0 && lcol[3] > 0.0 {
                    let mut run = Vec::with_capacity(n);
                    for i in 0..n {
                        if !is_full_circle && !theta_in_sector(x[i], th_lo_rad, th_hi_rad) {
                            if run.len() >= 2 {
                                sb.b2.push_polyline(&run, *linewidth, *linestyle, lcol);
                            }
                            run.clear();
                            continue;
                        }
                        if let Some(p) = pm.map_polar(x[i], y[i]) {
                            run.push(p);
                        } else if run.len() >= 2 {
                            sb.b2.push_polyline(&run, *linewidth, *linestyle, lcol);
                            run.clear();
                        } else {
                            run.clear();
                        }
                    }
                    if run.len() >= 2 {
                        sb.b2.push_polyline(&run, *linewidth, *linestyle, lcol);
                    }
                }
                if *marker != MarkerShape::None && *markersize > 0.0 {
                    let m_fill = markerfacecolor.unwrap_or(*color);
                    let m_edge = markeredgecolor.filter(|ec| ec.a > 0.0);
                    let m_ew = match (m_edge, *markeredgewidth) {
                        (Some(_), Some(w)) if w.is_finite() && w >= 0.0 => w,
                        (Some(_), _) => sb.theme.patch_linewidth.max(0.8),
                        (None, _) => 0.0,
                    };
                    if sb.options.instanced_markers
                        && let Some(shape_id) = marker_shape_id(*marker)
                    {
                        let inst_start = sb.marker_instances.len() as u32;
                        let raw_fill = color_to_arr(m_fill, *alpha);
                        let edge = m_edge
                            .map(|ec| color_to_arr(ec, *alpha))
                            .unwrap_or([0.0; 4]);
                        let fill = if marker.is_stroke_only() && edge[3] > 0.0 {
                            edge
                        } else {
                            raw_fill
                        };
                        let rad = (0.5 * *markersize) as f32;
                        for i in 0..n {
                            if (is_full_circle || theta_in_sector(x[i], th_lo_rad, th_hi_rad))
                                && let Some((px, py)) = pm.map_polar(x[i], y[i])
                            {
                                sb.marker_instances.push(MarkerInstance {
                                    cx: px as f32,
                                    cy: py as f32,
                                    radius: rad,
                                    shape_id,
                                    fill_color: fill,
                                    edge_color: edge,
                                    edge_width: m_ew as f32,
                                });
                            }
                        }
                        let inst_end = sb.marker_instances.len() as u32;
                        sb.push_marker_instances(Some(pb), inst_start, inst_end);
                    } else {
                        for i in 0..n {
                            if (is_full_circle || theta_in_sector(x[i], th_lo_rad, th_hi_rad))
                                && let Some((px, py)) = pm.map_polar(x[i], y[i])
                            {
                                sb.b2.push_marker(
                                    *marker,
                                    px,
                                    py,
                                    *markersize,
                                    m_fill,
                                    m_edge,
                                    m_ew,
                                    *alpha,
                                );
                            }
                        }
                    }
                }
            }
            SeriesSpec::Scatter {
                x,
                y,
                sizes,
                color,
                c_values,
                colormap,
                vmin,
                vmax,
                marker,
                edgecolor,
                edgewidth,
                alpha,
                ..
            } => {
                if *marker == MarkerShape::None {
                    continue;
                }
                let n = x.len().min(y.len());
                let cmap_ctx = if let Some(cv) = c_values.as_deref() {
                    let cmap = resolve_cmap(
                        sb.spec,
                        colormap.as_deref().unwrap_or(&theme.cmap_sequential),
                    );
                    let (lo, hi) = resolve_vmin_vmax(cv, *vmin, *vmax);
                    Some((cv, cmap, lo, hi))
                } else {
                    None
                };
                let default_area = theme.marker_size * theme.marker_size;
                if sb.options.instanced_markers
                    && let Some(shape_id) = marker_shape_id(*marker)
                {
                    let inst_start = sb.marker_instances.len() as u32;
                    let explicit_ec = edgecolor
                        .map(|ec| color_to_arr(ec, *alpha))
                        .filter(|arr| arr[3] > 0.0);
                    let ec_arr = explicit_ec
                        .filter(|_| edgewidth.is_finite() && *edgewidth > 0.0)
                        .unwrap_or([0.0; 4]);
                    let ew = if ec_arr[3] > 0.0 {
                        *edgewidth as f32
                    } else {
                        0.0
                    };
                    for i in 0..n {
                        if !is_full_circle && !theta_in_sector(x[i], th_lo_rad, th_hi_rad) {
                            continue;
                        }
                        let Some((px, py)) = pm.map_polar(x[i], y[i]) else {
                            continue;
                        };
                        let area = if sizes.is_empty() {
                            default_area
                        } else if sizes.len() == 1 {
                            sizes[0]
                        } else {
                            sizes.get(i).copied().unwrap_or(default_area)
                        };
                        if !area.is_finite() || area <= 0.0 {
                            continue;
                        }
                        let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
                            let v = cv.get(i).copied().unwrap_or(f64::NAN);
                            if !v.is_finite() {
                                continue;
                            }
                            cmap.sample(norm.normalize(v, lo, hi))
                        } else {
                            *color
                        };
                        let raw_fill = color_to_arr(pt_col, *alpha);
                        let eff_fill = if marker.is_stroke_only()
                            && let Some(ec) = explicit_ec
                        {
                            ec
                        } else {
                            raw_fill
                        };
                        sb.marker_instances.push(MarkerInstance {
                            cx: px as f32,
                            cy: py as f32,
                            radius: (0.5 * area.sqrt()) as f32,
                            shape_id,
                            fill_color: eff_fill,
                            edge_color: ec_arr,
                            edge_width: ew,
                        });
                    }
                    let inst_end = sb.marker_instances.len() as u32;
                    sb.push_marker_instances(Some(pb), inst_start, inst_end);
                } else {
                    for i in 0..n {
                        if !is_full_circle && !theta_in_sector(x[i], th_lo_rad, th_hi_rad) {
                            continue;
                        }
                        let Some((px, py)) = pm.map_polar(x[i], y[i]) else {
                            continue;
                        };
                        let area = if sizes.is_empty() {
                            default_area
                        } else if sizes.len() == 1 {
                            sizes[0]
                        } else {
                            sizes.get(i).copied().unwrap_or(default_area)
                        };
                        if !area.is_finite() || area <= 0.0 {
                            continue;
                        }
                        let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
                            let v = cv.get(i).copied().unwrap_or(f64::NAN);
                            if !v.is_finite() {
                                continue;
                            }
                            cmap.sample(norm.normalize(v, lo, hi))
                        } else {
                            *color
                        };
                        sb.b2.push_marker(
                            *marker,
                            px,
                            py,
                            area.sqrt(),
                            pt_col,
                            *edgecolor,
                            *edgewidth,
                            *alpha,
                        );
                    }
                }
            }
            SeriesSpec::Bar {
                positions,
                heights,
                bottoms,
                width,
                color,
                edgecolor,
                edgewidth,
                alpha,
                ..
            } => {
                let n = positions.len().min(heights.len());
                let half_w = 0.5 * width.abs();
                let fill_col = color_to_arr(*color, *alpha);
                let edge_col = edgecolor.map(|ec| color_to_arr(ec, *alpha));
                for i in 0..n {
                    let th = positions[i];
                    let h = heights[i];
                    let b = bottoms
                        .as_deref()
                        .and_then(|bs| bs.get(i).copied())
                        .unwrap_or(0.0);
                    if !th.is_finite() || !h.is_finite() || !b.is_finite() {
                        continue;
                    }
                    if !is_full_circle && !theta_in_sector(th, th_lo_rad, th_hi_rad) {
                        continue;
                    }
                    let Some(r0) = pm.r_to_px(b) else { continue };
                    let Some(r1) = pm.r_to_px(b + h) else {
                        continue;
                    };
                    let r_in = r0.min(r1).max(pm.inner_r);
                    let r_out = r0.max(r1).max(pm.inner_r);
                    if r_out <= r_in {
                        continue;
                    }
                    let segs = ((2.0 * half_w / 0.08).ceil() as usize).clamp(4, 32);
                    let mut outer_pts = Vec::with_capacity(segs + 1);
                    let mut inner_pts = Vec::with_capacity(segs + 1);
                    for s in 0..=segs {
                        let a = pm.display_angle(
                            (th - half_w) + (2.0 * half_w) * (s as f64 / segs as f64),
                        );
                        let (sa, ca) = a.sin_cos();
                        inner_pts.push((pm.cx + r_in * ca, pm.cy - r_in * sa));
                        outer_pts.push((pm.cx + r_out * ca, pm.cy - r_out * sa));
                    }
                    for s in 0..segs {
                        sb.b2.push_quad(
                            inner_pts[s],
                            outer_pts[s],
                            outer_pts[s + 1],
                            inner_pts[s + 1],
                            fill_col,
                        );
                    }
                    if let Some(ec) = edge_col
                        && *edgewidth > 0.0
                    {
                        let mut outline = Vec::with_capacity(segs * 2 + 3);
                        outline.extend_from_slice(&outer_pts);
                        outline.extend(inner_pts.iter().rev().copied());
                        outline.push(outer_pts[0]);
                        sb.b2.push_solid_polyline(&outline, *edgewidth, ec);
                    }
                }
            }
            SeriesSpec::FillBetween {
                x,
                y1,
                y2,
                color,
                alpha,
                edgecolor,
                edgewidth,
                ..
            } => {
                let n = x.len().min(y1.len()).min(y2.len());
                let fill_col = color_to_arr(*color, *alpha);
                let edge_col = edgecolor.map(|ec| color_to_arr(ec, *alpha));
                let mut p1_run = Vec::with_capacity(n);
                let mut p2_run = Vec::with_capacity(n);
                for i in 0..n {
                    if !is_full_circle && !theta_in_sector(x[i], th_lo_rad, th_hi_rad) {
                        continue;
                    }
                    if let (Some(a), Some(b)) =
                        (pm.map_polar(x[i], y1[i]), pm.map_polar(x[i], y2[i]))
                    {
                        p1_run.push(a);
                        p2_run.push(b);
                    }
                }
                if p1_run.len() >= 2 {
                    if fill_col[3] > 0.0 {
                        for i in 0..(p1_run.len() - 1) {
                            sb.b2.push_quad(
                                p1_run[i],
                                p1_run[i + 1],
                                p2_run[i + 1],
                                p2_run[i],
                                fill_col,
                            );
                        }
                    }
                    if let Some(ec) = edge_col
                        && *edgewidth > 0.0
                        && ec[3] > 0.0
                    {
                        sb.b2.push_solid_polyline(&p1_run, *edgewidth, ec);
                        sb.b2.push_solid_polyline(&p2_run, *edgewidth, ec);
                    }
                }
            }
            SeriesSpec::ErrorBar {
                x,
                y,
                xerr,
                yerr,
                color,
                linewidth,
                capsize,
                marker,
                markersize,
                alpha,
                ..
            } => {
                tessellate_polar_errorbar(
                    sb,
                    pb,
                    x,
                    y,
                    xerr.as_deref(),
                    yerr.as_deref(),
                    *color,
                    *linewidth,
                    *capsize,
                    *marker,
                    *markersize,
                    *alpha,
                    &pm,
                    is_full_circle,
                    th_lo_rad,
                    th_hi_rad,
                );
            }
            SeriesSpec::Stem {
                x,
                y,
                baseline,
                line_color,
                marker_color,
                linewidth,
                markersize,
                alpha,
                ..
            } => {
                tessellate_polar_stem(
                    sb,
                    pb,
                    x,
                    y,
                    *baseline,
                    *line_color,
                    *marker_color,
                    *linewidth,
                    *markersize,
                    *alpha,
                    &pm,
                    is_full_circle,
                    th_lo_rad,
                    th_hi_rad,
                    ang_lo,
                    ang_hi,
                );
            }
            SeriesSpec::Contour {
                x,
                y,
                z,
                nrows,
                ncols,
                levels,
                filled,
                extend,
                colormap,
                vmin,
                vmax,
                linewidth,
                alpha,
                ..
            } => {
                tessellate_polar_contour(
                    &mut sb.b2,
                    sb.spec,
                    x,
                    y,
                    z,
                    *nrows,
                    *ncols,
                    levels,
                    *filled,
                    *extend,
                    colormap,
                    *vmin,
                    *vmax,
                    norm,
                    *linewidth,
                    *alpha,
                    &pm,
                    is_full_circle,
                    th_lo_rad,
                    th_hi_rad,
                );
            }
            SeriesSpec::Quiver {
                x,
                y,
                u,
                v,
                color,
                scale,
                linewidth,
                head_length,
                head_width,
                alpha,
                ..
            } => {
                tessellate_polar_quiver(
                    &mut sb.b2,
                    x,
                    y,
                    u,
                    v,
                    *color,
                    *scale,
                    *linewidth,
                    *head_length,
                    *head_width,
                    *alpha,
                    &pm,
                    is_full_circle,
                    th_lo_rad,
                    th_hi_rad,
                );
            }
            _ => {}
        }
    }
    sb.flush_2d();

    // Unclipped outer circular/sector spine, inner annular ring, radial borders & labels
    sb.begin_2d(None);
    let polar_accent = ax.config.x_color.or(ax.config.y_color);
    let edge_col = color_to_arr(polar_accent.unwrap_or(theme.axes_edgecolor), 1.0);
    let theta_tick_col = ax
        .config
        .x_color
        .or(ax.config.y_color)
        .unwrap_or(theme.tick_color);
    let r_tick_col = ax
        .config
        .y_color
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let theta_lbl_col = ax
        .config
        .x_color
        .or(ax.config.y_color)
        .unwrap_or(theme.label_color);
    let r_lbl_col = ax
        .config
        .y_color
        .or(ax.config.x_color)
        .unwrap_or(theme.label_color);
    if is_full_circle {
        push_circle_outline(
            &mut sb.b2,
            pm.cx,
            pm.cy,
            pm.outer_r,
            72,
            theme.axes_linewidth,
            edge_col,
        );
        if pm.inner_r > 0.5 {
            push_circle_outline(
                &mut sb.b2,
                pm.cx,
                pm.cy,
                pm.inner_r,
                64,
                theme.axes_linewidth,
                edge_col,
            );
        }
    } else {
        push_polar_arc(
            &mut sb.b2,
            pm.cx,
            pm.cy,
            pm.outer_r,
            ang_lo,
            ang_hi,
            72,
            theme.axes_linewidth,
            edge_col,
        );
        if pm.inner_r > 0.5 {
            push_polar_arc(
                &mut sb.b2,
                pm.cx,
                pm.cy,
                pm.inner_r,
                ang_lo,
                ang_hi,
                64,
                theme.axes_linewidth,
                edge_col,
            );
        }
        if polar.show_r_border {
            for &ang in &[ang_lo, ang_hi] {
                let (sa, ca) = ang.sin_cos();
                sb.b2.push_line_segment(
                    pm.cx + pm.inner_r * ca,
                    pm.cy - pm.inner_r * sa,
                    pm.cx + pm.outer_r * ca,
                    pm.cy - pm.outer_r * sa,
                    theme.axes_linewidth,
                    edge_col,
                );
            }
        }
    }

    let lbl_r = pm.outer_r + theme.tick_major_pad + 3.5;
    for k in spoke_k_min..=spoke_k_max {
        let deg = k as f64 * step_deg;
        if is_full_circle && (deg - th_hi_deg).abs() < 1e-6 {
            continue;
        }
        let ang = pm.display_angle(deg.to_radians());
        let (sa, ca) = ang.sin_cos();
        let align = if ca > 0.3 {
            TextAlign::Left
        } else if ca < -0.3 {
            TextAlign::Right
        } else {
            TextAlign::Center
        };
        let text = if (deg - deg.round()).abs() < 1e-6 {
            format!("{}°", deg.round() as i64)
        } else {
            format!("{deg:.1}°")
        };
        sb.labels.push(TextLabel {
            text,
            x_pt: pm.cx + lbl_r * ca,
            y_pt: pm.cy - lbl_r * sa,
            font_size_pt: theme.tick_label_size,
            weight: FontWeight::Normal,
            color: theta_tick_col,
            align,
            rotation_deg: 0.0,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
        });
    }

    // Radial tick labels: for partial sectors (< 360°), place cleanly outside the start
    // boundary spoke into the open cutout (matching UltraPlot); for full circles, use r_label_pos_deg.
    let dir_sign = if polar.theta_dir < 0.0 { -1.0 } else { 1.0 };
    let r_label_pos = if !is_full_circle {
        th_lo_deg
    } else if polar.r_label_pos_deg.is_finite() {
        polar.r_label_pos_deg
    } else {
        22.5
    };
    let r_label_ang = pm.display_angle(r_label_pos.to_radians());
    let (rsa, rca) = r_label_ang.sin_cos();
    let (ext_nx, ext_ny, r_align) = if !is_full_circle {
        let nx = dir_sign * rsa;
        let ny = dir_sign * rca;
        let al = if nx < -0.3 {
            TextAlign::Right
        } else if nx > 0.3 {
            TextAlign::Left
        } else {
            TextAlign::Center
        };
        (nx, ny, al)
    } else {
        (0.0, 0.0, TextAlign::Center)
    };
    let ext_pad = if !is_full_circle { 5.5 } else { 0.0 };
    let r_fs = (theme.tick_label_size * 0.92).max(6.5);
    let min_dr_px = if pm.outer_r < 55.0 { r_fs * 1.4 } else { 0.0 };
    let near_spoke =
        is_full_circle && ((r_label_pos / step_deg).round() * step_deg - r_label_pos).abs() < 10.0;
    let min_rr = if pm.inner_r > 0.5 {
        pm.inner_r - 0.5
    } else {
        4.0
    };
    let max_rr = if near_spoke {
        pm.outer_r - 2.0
    } else {
        pm.outer_r + 0.5
    };
    let mut last_r_px: Option<f64> = None;
    for t in &r_ticks {
        if t.label.is_empty() || t.value < pm.r_min - 1e-9 || t.value > pm.r_max + 1e-9 {
            continue;
        }
        let Some(rr) = pm.r_to_px(t.value) else {
            continue;
        };
        if rr < min_rr || rr > max_rr {
            continue;
        }
        if let Some(prev_rr) = last_r_px
            && min_dr_px > 0.0
            && (rr - prev_rr).abs() < min_dr_px
        {
            continue;
        }
        last_r_px = Some(rr);
        sb.labels.push(TextLabel {
            text: t.label.clone(),
            x_pt: pm.cx + rr * rca + ext_nx * ext_pad,
            y_pt: pm.cy - rr * rsa + ext_ny * ext_pad,
            font_size_pt: r_fs,
            weight: FontWeight::Normal,
            color: r_tick_col,
            align: r_align,
            rotation_deg: 0.0,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
        });
    }

    // Optional theta_label at top/outer arc and r_label along radial axis
    if let Some(tl) = polar
        .theta_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        sb.labels.push(TextLabel {
            text: tl.to_string(),
            x_pt: pm.cx,
            y_pt: (pm.cy - pm.outer_r - theme.tick_major_pad - theme.tick_label_size - 7.0)
                .max(pb.y + 4.0),
            font_size_pt: theme.label_size,
            weight: FontWeight::Normal,
            color: theta_lbl_col,
            align: TextAlign::Center,
            rotation_deg: 0.0,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
        });
    }
    if let Some(rl) = polar
        .r_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let r_mid = 0.5 * (pm.inner_r + pm.outer_r);
        let perp_off = (theme.tick_label_size * 0.8 + 5.0).max(10.0);
        let rot = if rca >= 0.0 {
            -r_label_ang.to_degrees()
        } else {
            180.0 - r_label_ang.to_degrees()
        };
        sb.labels.push(TextLabel {
            text: rl.to_string(),
            x_pt: pm.cx + r_mid * rca - perp_off * rsa,
            y_pt: pm.cy - r_mid * rsa - perp_off * rca,
            font_size_pt: theme.label_size,
            weight: FontWeight::Normal,
            color: r_lbl_col,
            align: TextAlign::Center,
            rotation_deg: rot,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
        });
    }
    sb.flush_2d();

    Ok(())
}

pub(crate) struct GeoRenderParams {
    pub projection: GeoProjection,
    pub show_coastlines: bool,
    pub show_graticules: bool,
    pub ocean_color: Option<Color>,
    pub land_color: Option<Color>,
    pub show_borders: bool,
    pub show_rivers: bool,
    pub center_lon: f64,
    pub lonlim: Option<(f64, f64)>,
    pub latlim: Option<(f64, f64)>,
    pub boundinglat: Option<f64>,
    pub lon_step: Option<f64>,
    pub lat_step: Option<f64>,
    pub show_labels: bool,
    pub show_lon_labels: Option<bool>,
    pub show_lat_labels: Option<bool>,
    pub dms: bool,
    pub show_lakes: bool,
    pub round_boundary: bool,
    pub show_minor_graticules: Option<bool>,
    pub coast_color: Option<Color>,
    pub border_color: Option<Color>,
    pub river_color: Option<Color>,
    pub lake_color: Option<Color>,
    pub show_innerborders: bool,
    pub innerborders_color: Option<Color>,
}

fn geo_effective_lat_range(
    proj: GeoProjection,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
) -> (f64, f64) {
    let (def0, def1) = match proj {
        GeoProjection::NorthPolarStereo { .. }
        | GeoProjection::NorthPolarAeqd { .. }
        | GeoProjection::NorthPolarLaea { .. }
        | GeoProjection::NorthPolarGnomonic { .. } => (0.0, 90.0),
        GeoProjection::SouthPolarStereo { .. }
        | GeoProjection::SouthPolarAeqd { .. }
        | GeoProjection::SouthPolarLaea { .. }
        | GeoProjection::SouthPolarGnomonic { .. } => (-90.0, 0.0),
        _ => (-90.0, 90.0),
    };
    let (mut lat0, mut lat1) = match latlim {
        Some((a, b)) if a.is_finite() && b.is_finite() => {
            (a.min(b).clamp(-90.0, 90.0), a.max(b).clamp(-90.0, 90.0))
        }
        _ => (def0, def1),
    };
    if let Some(blat) = boundinglat
        && blat.is_finite()
    {
        match proj {
            GeoProjection::NorthPolarStereo { .. }
            | GeoProjection::NorthPolarAeqd { .. }
            | GeoProjection::NorthPolarLaea { .. }
            | GeoProjection::NorthPolarGnomonic { .. } => {
                lat0 = lat0.max(blat.clamp(def0, 89.9));
            }
            GeoProjection::SouthPolarStereo { .. }
            | GeoProjection::SouthPolarAeqd { .. }
            | GeoProjection::SouthPolarLaea { .. }
            | GeoProjection::SouthPolarGnomonic { .. } => {
                lat1 = lat1.min(blat.clamp(-89.9, def1));
            }
            _ => {}
        }
    }
    (lat0, lat1)
}

fn clip_poly_half_plane(
    poly: &[(f64, f64)],
    is_lat: bool,
    bound: f64,
    keep_ge: bool,
) -> Vec<(f64, f64)> {
    if poly.len() < 3 {
        return Vec::new();
    }
    let inside = |p: (f64, f64)| -> bool {
        let v = if is_lat { p.1 } else { p.0 };
        if keep_ge { v >= bound } else { v <= bound }
    };
    let intersect = |a: (f64, f64), b: (f64, f64)| -> (f64, f64) {
        let va = if is_lat { a.1 } else { a.0 };
        let vb = if is_lat { b.1 } else { b.0 };
        let dv = vb - va;
        let t = if dv.abs() < 1e-12 {
            0.5
        } else {
            ((bound - va) / dv).clamp(0.0, 1.0)
        };
        (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))
    };

    let mut out = Vec::with_capacity(poly.len());
    let mut prev = *poly.last().unwrap();
    let mut prev_in = inside(prev);
    for &cur in poly {
        let cur_in = inside(cur);
        if cur_in {
            if !prev_in {
                out.push(intersect(prev, cur));
            }
            out.push(cur);
        } else if prev_in {
            out.push(intersect(prev, cur));
        }
        prev = cur;
        prev_in = cur_in;
    }
    out
}

fn clip_poly_to_lonlat_box(
    poly: &[(f64, f64)],
    lon_clip: Option<(f64, f64)>,
    lat_clip: Option<(f64, f64)>,
) -> Vec<(f64, f64)> {
    let mut cur = poly.to_vec();
    if let Some((lat0, lat1)) = lat_clip {
        cur = clip_poly_half_plane(&cur, true, lat0, true);
        cur = clip_poly_half_plane(&cur, true, lat1, false);
    }
    if let Some((lon0, lon1)) = lon_clip {
        cur = clip_poly_half_plane(&cur, false, lon0, true);
        cur = clip_poly_half_plane(&cur, false, lon1, false);
    }
    cur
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

fn prepare_geo_polygons(
    poly: &[(f64, f64)],
    proj: GeoProjection,
    center_lon: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
    round_boundary: bool,
) -> Vec<Vec<(f64, f64)>> {
    if poly.len() < 3 {
        return Vec::new();
    }
    // Drop explicit closing vertex duplicate if present for clean Sutherland-Hodgman
    let base: &[(f64, f64)] = if poly.len() >= 4
        && (poly.first().unwrap().0 - poly.last().unwrap().0).abs() < 1e-9
        && (poly.first().unwrap().1 - poly.last().unwrap().1).abs() < 1e-9
    {
        &poly[..poly.len() - 1]
    } else {
        poly
    };

    let clip_boundary = round_boundary
        && (lonlim.is_some() || latlim.is_some() || boundinglat.is_some() || proj.is_polar());
    let lat_clip =
        if clip_boundary && (latlim.is_some() || boundinglat.is_some() || proj.is_polar()) {
            Some(geo_effective_lat_range(proj, latlim, boundinglat))
        } else {
            None
        };
    let lon_clip = if clip_boundary {
        lonlim.and_then(|(a, b)| {
            if a.is_finite() && b.is_finite() {
                Some((a.min(b), a.max(b)))
            } else {
                None
            }
        })
    } else {
        None
    };

    if let Some((lon0, lon1)) = lon_clip {
        let mut results = Vec::new();
        let shifts: &[f64] = if lon0 < -180.0 || lon1 > 180.0 {
            &[-360.0, 0.0, 360.0]
        } else {
            &[0.0]
        };
        for &shift in shifts {
            let shifted: Vec<(f64, f64)> =
                base.iter().map(|&(lon, lat)| (lon + shift, lat)).collect();
            let clipped = clip_poly_to_lonlat_box(&shifted, Some((lon0, lon1)), lat_clip);
            if clipped.len() >= 3 {
                results.push(clipped);
            }
        }
        return results;
    }

    let eff_clon = proj.effective_center_lon(center_lon);
    if !proj.is_polar() && eff_clon.abs() > 1e-6 {
        let norm_shift = |lon: f64| -> f64 {
            let mut d = (lon - eff_clon + 180.0).rem_euclid(360.0) - 180.0;
            if d <= -180.0 {
                d += 360.0;
            }
            d
        };
        let mut crosses_seam = false;
        for w in poly.windows(2) {
            if (w[1].0 - w[0].0).abs() <= 180.0
                && (norm_shift(w[1].0) - norm_shift(w[0].0)).abs() > 180.0
            {
                crosses_seam = true;
                break;
            }
        }
        if crosses_seam {
            let mut unwrapped = Vec::with_capacity(base.len());
            let first_s = norm_shift(base[0].0);
            unwrapped.push((first_s, base[0].1));
            for i in 1..base.len() {
                let prev_orig = base[i - 1].0;
                let cur_orig = base[i].0;
                let prev_s = unwrapped[i - 1].0;
                let mut d = cur_orig - prev_orig;
                if d > 180.0 {
                    d -= 360.0;
                } else if d < -180.0 {
                    d += 360.0;
                }
                unwrapped.push((prev_s + d, base[i].1));
            }
            let min_s = unwrapped.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
            let max_s = unwrapped
                .iter()
                .map(|p| p.0)
                .fold(f64::NEG_INFINITY, f64::max);
            let mut results = Vec::new();
            let k_min = ((-180.0 - max_s) / 360.0).floor() as i32;
            let k_max = ((180.0 - min_s) / 360.0).ceil() as i32;
            for k in k_min..=k_max {
                let offset = k as f64 * 360.0;
                let shifted_copy: Vec<(f64, f64)> = unwrapped
                    .iter()
                    .map(|&(ls, lat)| (ls + offset, lat))
                    .collect();
                let clipped =
                    clip_poly_to_lonlat_box(&shifted_copy, Some((-179.9999, 179.9999)), lat_clip);
                if clipped.len() >= 3 {
                    results.push(
                        clipped
                            .into_iter()
                            .map(|(ls, lat)| (ls + eff_clon, lat))
                            .collect(),
                    );
                }
            }
            return results;
        }
    }

    let clipped = clip_poly_to_lonlat_box(base, None, lat_clip);
    if clipped.len() >= 3 {
        vec![clipped]
    } else {
        Vec::new()
    }
}

fn clip_geo_polylines_for_render(
    poly: &[(f64, f64)],
    proj: GeoProjection,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
    round_boundary: bool,
) -> Vec<Vec<(f64, f64)>> {
    if poly.len() < 2 {
        return Vec::new();
    }
    let clip_boundary = round_boundary
        && (lonlim.is_some() || latlim.is_some() || boundinglat.is_some() || proj.is_polar());
    if !clip_boundary {
        return vec![poly.to_vec()];
    }
    let lat_clip = if latlim.is_some() || boundinglat.is_some() || proj.is_polar() {
        Some(geo_effective_lat_range(proj, latlim, boundinglat))
    } else {
        None
    };
    let lon_clip = lonlim.and_then(|(a, b)| {
        if a.is_finite() && b.is_finite() {
            Some((a.min(b), a.max(b)))
        } else {
            None
        }
    });

    let clip_seg = |p0: (f64, f64), p1: (f64, f64)| -> Option<((f64, f64), (f64, f64))> {
        let mut t0 = 0.0_f64;
        let mut t1 = 1.0_f64;
        let dx = p1.0 - p0.0;
        let dy = p1.1 - p0.1;
        let mut clip_dim = |p: f64, d: f64, min_v: f64, max_v: f64| -> bool {
            if d.abs() < 1e-12 {
                return p >= min_v && p <= max_v;
            }
            let a = (min_v - p) / d;
            let b = (max_v - p) / d;
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            t0 = t0.max(lo);
            t1 = t1.min(hi);
            t0 <= t1
        };
        if let Some((lon0, lon1)) = lon_clip
            && !clip_dim(p0.0, dx, lon0, lon1)
        {
            return None;
        }
        if let Some((lat0, lat1)) = lat_clip
            && !clip_dim(p0.1, dy, lat0, lat1)
        {
            return None;
        }
        Some((
            (p0.0 + t0 * dx, p0.1 + t0 * dy),
            (p0.0 + t1 * dx, p0.1 + t1 * dy),
        ))
    };

    let shifts: &[f64] = match lon_clip {
        Some((lon0, lon1)) if lon0 < -180.0 || lon1 > 180.0 => &[-360.0, 0.0, 360.0],
        _ => &[0.0],
    };
    let mut out = Vec::new();
    for &shift in shifts {
        let mut cur = Vec::new();
        for w in poly.windows(2) {
            let a = (w[0].0 + shift, w[0].1);
            let b = (w[1].0 + shift, w[1].1);
            if let Some((ca, cb)) = clip_seg(a, b) {
                if cur.is_empty() {
                    cur.push(ca);
                } else if let Some(&(lx, ly)) = cur.last()
                    && ((lx - ca.0).abs() > 1e-7 || (ly - ca.1).abs() > 1e-7)
                {
                    if cur.len() >= 2 {
                        out.push(std::mem::take(&mut cur));
                    } else {
                        cur.clear();
                    }
                    cur.push(ca);
                }
                cur.push(cb);
            } else if cur.len() >= 2 {
                out.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
        if cur.len() >= 2 {
            out.push(cur);
        }
    }
    out
}

pub(crate) fn tessellate_axes_geo(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
    params: &GeoRenderParams,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let theme = sb.theme;
    let projection = params.projection;
    let center_lon = params.center_lon;
    let _extent_bounds = projection_extent_bounds(
        projection,
        center_lon,
        params.lonlim,
        params.latlim,
        params.boundinglat,
    );
    let mapper = DataMapper2D {
        plot_box: pb,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &plotato_core::ScaleKind::Linear,
        yscale: &plotato_core::ScaleKind::Linear,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    };

    sb.begin_2d(Some(pb));
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    sb.b2
        .push_rect(pb.x, pb.y, pb.width, pb.height, color_to_arr(bg, 1.0));

    let bg_lum = 0.2126 * bg.r + 0.7152 * bg.g + 0.0722 * bg.b;
    let eff_ocean = params.ocean_color.unwrap_or(bg);
    let eff_land = params.land_color.unwrap_or_else(|| {
        if bg_lum < 0.35 {
            bg.lerp(Color::WHITE, 0.35)
        } else {
            Color::BLACK
        }
    });
    let eff_lake = params
        .lake_color
        .or(params.ocean_color)
        .unwrap_or(eff_ocean);

    // 1. Fill projection boundary with ocean color
    let boundary_map = projection_extent_boundary(
        projection,
        center_lon,
        params.lonlim,
        params.latlim,
        params.boundinglat,
        params.round_boundary,
    );
    let mut boundary_px = Vec::with_capacity(boundary_map.len());
    for &[mx, my] in &boundary_map {
        if let Some(p) = mapper.map_point(mx, my) {
            boundary_px.push(p);
        }
    }
    if boundary_px.len() >= 3 {
        push_polygon_ear_clip(&mut sb.b2, &boundary_px, color_to_arr(eff_ocean, 1.0));
    }

    let default_step = match projection {
        GeoProjection::Orthographic { .. } => 20.0,
        _ => 30.0,
    };
    let lon_step = params
        .lon_step
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(default_step);
    let lat_step = params
        .lat_step
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(default_step);

    let mut order: Vec<usize> = (0..ax.series.len()).collect();
    order.sort_by_key(|&i| series_zorder(&ax.series[i]));
    let norm = &ax.config.color_norm;
    let is_filled_geo_grid = |s: &SeriesSpec| {
        matches!(
            s,
            SeriesSpec::QuadMesh { .. }
                | SeriesSpec::Image { .. }
                | SeriesSpec::GeoRaster { .. }
                | SeriesSpec::Contour { filled: true, .. }
                | SeriesSpec::TriColor { .. }
                | SeriesSpec::TriContour { filled: true, .. }
                | SeriesSpec::HexBin { .. }
        )
    };

    // 2. Draw filled 2D gridded overlays (Contourf, QuadMesh, Image, TriColor, filled TriContour, HexBin) underneath land polygons & coastlines
    for &idx in &order {
        if !is_filled_geo_grid(&ax.series[idx]) {
            continue;
        }
        match &ax.series[idx] {
            SeriesSpec::Contour {
                x,
                y,
                z,
                nrows,
                ncols,
                levels,
                filled: true,
                extend,
                colormap,
                vmin,
                vmax,
                linewidth,
                alpha,
                ..
            } => {
                tessellate_geo_contour(
                    &mut sb.b2,
                    sb.spec,
                    x,
                    y,
                    z,
                    *nrows,
                    *ncols,
                    levels,
                    true,
                    *extend,
                    colormap,
                    *vmin,
                    *vmax,
                    norm,
                    *linewidth,
                    *alpha,
                    !sb.options.msaa,
                    projection,
                    center_lon,
                    &mapper,
                );
            }
            SeriesSpec::QuadMesh {
                x_edges,
                y_edges,
                z,
                nrows,
                ncols,
                colormap,
                vmin,
                vmax,
                alpha,
                ..
            } => {
                tessellate_geo_quadmesh(
                    &mut sb.b2, sb.spec, x_edges, y_edges, z, *nrows, *ncols, false, colormap,
                    *vmin, *vmax, norm, *alpha, projection, center_lon, &mapper,
                );
            }
            SeriesSpec::Image {
                data,
                nrows,
                ncols,
                extent,
                colormap,
                vmin,
                vmax,
                origin_lower,
                alpha,
                ..
            } => {
                if *nrows > 0 && *ncols > 0 {
                    let [x0, x1, y0, y1] = extent.unwrap_or([-180.0, 180.0, -90.0, 90.0]);
                    let x_edges: Vec<f64> = (0..=*ncols)
                        .map(|c| x0 + (x1 - x0) * (c as f64) / (*ncols as f64))
                        .collect();
                    let y_edges: Vec<f64> = (0..=*nrows)
                        .map(|r| y0 + (y1 - y0) * (r as f64) / (*nrows as f64))
                        .collect();
                    tessellate_geo_quadmesh(
                        &mut sb.b2,
                        sb.spec,
                        &x_edges,
                        &y_edges,
                        data,
                        *nrows,
                        *ncols,
                        !*origin_lower,
                        colormap,
                        *vmin,
                        *vmax,
                        norm,
                        *alpha,
                        projection,
                        center_lon,
                        &mapper,
                    );
                }
            }
            SeriesSpec::GeoRaster {
                values,
                rgba,
                nrows,
                ncols,
                x_bounds,
                y_bounds,
                colormap,
                vmin,
                vmax,
                interpolation,
                alpha,
                source_crs,
                affine,
                ..
            } => {
                tessellate_geo_raster(
                    sb,
                    values,
                    rgba.as_deref(),
                    *nrows,
                    *ncols,
                    *x_bounds,
                    *y_bounds,
                    colormap,
                    *vmin,
                    *vmax,
                    norm,
                    *interpolation,
                    *alpha,
                    *source_crs,
                    *affine,
                    &mapper,
                )?;
            }
            SeriesSpec::TriContour {
                x,
                y,
                z,
                triangles,
                levels,
                filled: true,
                colormap,
                vmin,
                vmax,
                linewidth,
                alpha,
                ..
            } => {
                tessellate_geo_tricontour(
                    &mut sb.b2,
                    sb.spec,
                    x,
                    y,
                    z,
                    triangles.as_deref(),
                    levels,
                    true,
                    colormap,
                    *vmin,
                    *vmax,
                    norm,
                    *linewidth,
                    *alpha,
                    projection,
                    center_lon,
                    &mapper,
                );
            }
            SeriesSpec::TriColor {
                x,
                y,
                z,
                triangles,
                colormap,
                vmin,
                vmax,
                edgecolor,
                edgewidth,
                alpha,
                ..
            } => {
                tessellate_geo_tricolor(
                    &mut sb.b2,
                    sb.spec,
                    x,
                    y,
                    z,
                    triangles.as_deref(),
                    colormap,
                    *vmin,
                    *vmax,
                    norm,
                    *edgecolor,
                    *edgewidth,
                    *alpha,
                    projection,
                    center_lon,
                    &mapper,
                );
            }
            SeriesSpec::HexBin {
                x,
                y,
                gridsize,
                colormap,
                vmin,
                vmax,
                norm: hb_norm,
                alpha,
                ..
            } => {
                tessellate_geo_hexbin(
                    &mut sb.b2, sb.spec, x, y, *gridsize, colormap, *vmin, *vmax, hb_norm, *alpha,
                    projection, center_lon, &mapper,
                );
            }
            _ => {}
        }
    }

    // 3. World land polygons drawn ABOVE filled 2D gridded overlays so continents overlay gridded ocean data
    let mut ortho_coast_strokes: Vec<Vec<[f64; 2]>> = Vec::new();
    let fill_geo_polys =
        |sb: &mut SceneBuilder<'_>,
         polys: &[&[(f64, f64)]],
         fill_col: [f32; 4],
         collect_ortho_arcs: &mut Option<&mut Vec<Vec<[f64; 2]>>>| {
            for &poly in polys {
                match projection {
                    GeoProjection::Orthographic {
                        center_lon: ortho_clon,
                        center_lat: ortho_clat,
                    } => {
                        let clipped = orthographic_clip_polygon(poly, ortho_clon, ortho_clat);
                        for ring in clipped.fills {
                            let pts: Vec<(f64, f64)> = ring
                                .iter()
                                .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                                .collect();
                            if pts.len() >= 3 {
                                push_polygon_ear_clip(&mut sb.b2, &pts, fill_col);
                            }
                        }
                        if let Some(arcs) = collect_ortho_arcs {
                            arcs.extend(clipped.arcs);
                        }
                    }
                    _ if has_non_meridian_seam(projection) => {
                        for ring in project_seam_safe_polygon_rings(poly, projection, center_lon) {
                            let pts: Vec<(f64, f64)> = ring
                                .iter()
                                .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                                .collect();
                            if pts.len() >= 3 {
                                push_polygon_ear_clip(&mut sb.b2, &pts, fill_col);
                            }
                        }
                    }
                    _ => {
                        for ring in prepare_geo_polygons(
                            poly,
                            projection,
                            center_lon,
                            params.lonlim,
                            params.latlim,
                            params.boundinglat,
                            params.round_boundary,
                        ) {
                            let mut pts = Vec::with_capacity(ring.len());
                            for &(lon, lat) in &ring {
                                if let Some([mx, my]) =
                                    project_lonlat_shifted(lon, lat, projection, center_lon)
                                    && let Some(p) = mapper.map_point(mx, my)
                                {
                                    pts.push(p);
                                }
                            }
                            if pts.len() >= 3 {
                                push_polygon_ear_clip(&mut sb.b2, &pts, fill_col);
                            }
                        }
                    }
                }
            }
        };
    if (params.land_color.is_some() || params.show_coastlines) && eff_land.a > 0.0 {
        let land_col = color_to_arr(eff_land, 1.0);
        let mut arcs_ref = if params.show_coastlines {
            Some(&mut ortho_coast_strokes)
        } else {
            None
        };
        fill_geo_polys(sb, world_coastlines(), land_col, &mut arcs_ref);
    }

    // 3a-lakes. Major world lakes right after land polygons
    if params.show_lakes {
        let lake_col = color_to_arr(eff_lake, 1.0);
        let mut no_arcs = None;
        fill_geo_polys(sb, world_lakes(), lake_col, &mut no_arcs);
    }

    // 3b. World rivers (default #4A90D9, 0.5 pt)
    if params.show_rivers {
        let river_col = params
            .river_color
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or_else(|| color_to_arr(Color::from_hex("#4A90D9").unwrap(), 0.9));
        for &poly in world_rivers() {
            match projection {
                GeoProjection::Orthographic {
                    center_lon: ortho_clon,
                    center_lat: ortho_clat,
                } => {
                    for seg in orthographic_clip_polyline(poly, ortho_clon, ortho_clat) {
                        let pts: Vec<(f64, f64)> = seg
                            .iter()
                            .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                            .collect();
                        if pts.len() >= 2 {
                            sb.b2.push_solid_polyline(&pts, 0.5, river_col);
                        }
                    }
                }
                _ => {
                    for piece in clip_geo_polylines_for_render(
                        poly,
                        projection,
                        params.lonlim,
                        params.latlim,
                        params.boundinglat,
                        params.round_boundary,
                    ) {
                        for seg in project_polyline_lonlat_shifted(&piece, projection, center_lon) {
                            let pts: Vec<(f64, f64)> = seg
                                .iter()
                                .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                                .collect();
                            if pts.len() >= 2 {
                                sb.b2.push_solid_polyline(&pts, 0.5, river_col);
                            }
                        }
                    }
                }
            }
        }
    }

    // 3c. World borders (default #64748B, 0.4 pt)
    if params.show_borders {
        let border_col = params
            .border_color
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or_else(|| color_to_arr(Color::from_hex("#64748B").unwrap(), 0.85));
        for &poly in world_borders() {
            match projection {
                GeoProjection::Orthographic {
                    center_lon: ortho_clon,
                    center_lat: ortho_clat,
                } => {
                    for seg in orthographic_clip_polyline(poly, ortho_clon, ortho_clat) {
                        let pts: Vec<(f64, f64)> = seg
                            .iter()
                            .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                            .collect();
                        if pts.len() >= 2 {
                            sb.b2.push_solid_polyline(&pts, 0.4, border_col);
                        }
                    }
                }
                _ => {
                    for piece in clip_geo_polylines_for_render(
                        poly,
                        projection,
                        params.lonlim,
                        params.latlim,
                        params.boundinglat,
                        params.round_boundary,
                    ) {
                        for seg in project_polyline_lonlat_shifted(&piece, projection, center_lon) {
                            let pts: Vec<(f64, f64)> = seg
                                .iter()
                                .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                                .collect();
                            if pts.len() >= 2 {
                                sb.b2.push_solid_polyline(&pts, 0.4, border_col);
                            }
                        }
                    }
                }
            }
        }
    }

    // 3c2. Sub-national inner borders (default #808080, 0.45 pt)
    if params.show_innerborders {
        let inner_col = params
            .innerborders_color
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or_else(|| color_to_arr(Color::from_rgba8(0x80, 0x80, 0x80, 255), 0.85));
        for &poly in world_innerborders() {
            match projection {
                GeoProjection::Orthographic {
                    center_lon: ortho_clon,
                    center_lat: ortho_clat,
                } => {
                    for seg in orthographic_clip_polyline(poly, ortho_clon, ortho_clat) {
                        let pts: Vec<(f64, f64)> = seg
                            .iter()
                            .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                            .collect();
                        if pts.len() >= 2 {
                            sb.b2.push_solid_polyline(&pts, 0.45, inner_col);
                        }
                    }
                }
                _ => {
                    for piece in clip_geo_polylines_for_render(
                        poly,
                        projection,
                        params.lonlim,
                        params.latlim,
                        params.boundinglat,
                        params.round_boundary,
                    ) {
                        for seg in project_polyline_lonlat_shifted(&piece, projection, center_lon) {
                            let pts: Vec<(f64, f64)> = seg
                                .iter()
                                .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                                .collect();
                            if pts.len() >= 2 {
                                sb.b2.push_solid_polyline(&pts, 0.45, inner_col);
                            }
                        }
                    }
                }
            }
        }
    }

    // 3d. World coastline strokes on top of land/lakes/filled fields/rivers/borders
    if params.show_coastlines {
        let coast_stroke = params
            .coast_color
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or_else(|| color_to_arr(theme.axes_edgecolor, 0.78));
        match projection {
            GeoProjection::Orthographic {
                center_lon: ortho_clon,
                center_lat: ortho_clat,
            } => {
                if ortho_coast_strokes.is_empty() {
                    for &poly in world_coastlines() {
                        let clipped = orthographic_clip_polygon(poly, ortho_clon, ortho_clat);
                        ortho_coast_strokes.extend(clipped.arcs);
                    }
                }
                for seg in ortho_coast_strokes {
                    let pts: Vec<(f64, f64)> = seg
                        .iter()
                        .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                        .collect();
                    if pts.len() >= 2 {
                        sb.b2.push_solid_polyline(&pts, 0.6, coast_stroke);
                    }
                }
            }
            _ => {
                for &poly in world_coastlines() {
                    for piece in clip_geo_polylines_for_render(
                        poly,
                        projection,
                        params.lonlim,
                        params.latlim,
                        params.boundinglat,
                        params.round_boundary,
                    ) {
                        for seg in project_polyline_lonlat_shifted(&piece, projection, center_lon) {
                            let pts: Vec<(f64, f64)> = seg
                                .iter()
                                .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                                .collect();
                            if pts.len() >= 2 {
                                sb.b2.push_solid_polyline(&pts, 0.6, coast_stroke);
                            }
                        }
                    }
                }
            }
        }
    }

    // 3e. Graticule lines (20° on Orthographic, 30° on other projections unless overridden)
    if params.show_graticules {
        let grat_col = color_to_arr(theme.grid_color, theme.grid_alpha.max(0.24));
        let grat_lw = theme.grid_linewidth.clamp(0.45, 0.65);
        let minor_col = color_to_arr(theme.grid_color, 0.14);
        if params.show_minor_graticules.unwrap_or(true) {
            for seg in graticule_lines_shifted(
                projection,
                center_lon,
                lon_step * 0.5,
                lat_step * 0.5,
                params.lonlim,
                params.latlim,
                params.boundinglat,
            ) {
                let pts: Vec<(f64, f64)> = seg
                    .iter()
                    .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                    .collect();
                if pts.len() >= 2 {
                    sb.b2.push_solid_polyline(&pts, 0.40, minor_col);
                }
            }
        }
        for seg in graticule_lines_shifted(
            projection,
            center_lon,
            lon_step,
            lat_step,
            params.lonlim,
            params.latlim,
            params.boundinglat,
        ) {
            let pts: Vec<(f64, f64)> = seg
                .iter()
                .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                .collect();
            if pts.len() >= 2 {
                sb.b2.push_solid_polyline(&pts, grat_lw, grat_col);
            }
        }
    }

    // 3f. Projected polygon patches (e.g. choropleths) above land/graticules and below point/line overlays
    let tessellate_geo_polygon_ring =
        |sb: &mut SceneBuilder<'_>,
         lonlat: &[(f64, f64)],
         fill_col: [f32; 4],
         edge_col: Option<([f32; 4], f64)>| {
            if lonlat.len() < 3 {
                return;
            }
            match projection {
                GeoProjection::Orthographic {
                    center_lon: ortho_clon,
                    center_lat: ortho_clat,
                } => {
                    let clipped = orthographic_clip_polygon(lonlat, ortho_clon, ortho_clat);
                    for ring in clipped.fills {
                        let mut pts: Vec<(f64, f64)> = ring
                            .iter()
                            .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                            .collect();
                        if pts.len() >= 3 {
                            if fill_col[3] > 0.0 {
                                push_polygon_ear_clip(&mut sb.b2, &pts, fill_col);
                            }
                            if let Some((ec, ew)) = edge_col {
                                pts.push(pts[0]);
                                sb.b2.push_solid_polyline(&pts, ew, ec);
                            }
                        }
                    }
                }
                _ if has_non_meridian_seam(projection) => {
                    for ring in project_seam_safe_polygon_rings(lonlat, projection, center_lon) {
                        let mut pts: Vec<(f64, f64)> = ring
                            .iter()
                            .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                            .collect();
                        if pts.len() >= 3 {
                            if fill_col[3] > 0.0 {
                                push_polygon_ear_clip(&mut sb.b2, &pts, fill_col);
                            }
                            if let Some((ec, ew)) = edge_col {
                                pts.push(pts[0]);
                                sb.b2.push_solid_polyline(&pts, ew, ec);
                            }
                        }
                    }
                }
                _ => {
                    for ring in prepare_geo_polygons(
                        lonlat,
                        projection,
                        center_lon,
                        params.lonlim,
                        params.latlim,
                        params.boundinglat,
                        params.round_boundary,
                    ) {
                        let mut pts = Vec::with_capacity(ring.len() + 1);
                        for &(lon, lat) in &ring {
                            if let Some([mx, my]) =
                                project_lonlat_shifted(lon, lat, projection, center_lon)
                                && let Some(p) = mapper.map_point(mx, my)
                            {
                                pts.push(p);
                            }
                        }
                        if pts.len() >= 3 {
                            if fill_col[3] > 0.0 {
                                push_polygon_ear_clip(&mut sb.b2, &pts, fill_col);
                            }
                            if let Some((ec, ew)) = edge_col {
                                pts.push(pts[0]);
                                sb.b2.push_solid_polyline(&pts, ew, ec);
                            }
                        }
                    }
                }
            }
        };

    for patch in &ax.patches {
        if let PatchSpec::Polygon {
            points,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } = patch
        {
            let lonlat: Vec<(f64, f64)> = points.iter().map(|&[lon, lat]| (lon, lat)).collect();
            let fill_col = color_to_arr(*facecolor, *alpha);
            let edge_col = edgecolor
                .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                .map(|c| (color_to_arr(c, *alpha), *edgewidth));
            tessellate_geo_polygon_ring(sb, &lonlat, fill_col, edge_col);
        }
    }

    // 4. Projected non-filled data series (Line, Scatter, line Contour, Quiver) sorted by zorder
    for idx in order {
        if is_filled_geo_grid(&ax.series[idx]) {
            continue;
        }
        match &ax.series[idx] {
            SeriesSpec::Line {
                x,
                y,
                color,
                linewidth,
                linestyle,
                marker,
                markersize,
                markerfacecolor,
                markeredgecolor,
                markeredgewidth,
                alpha,
                ..
            } => {
                let n = x.len().min(y.len());
                let lonlat_pts: Vec<(f64, f64)> = (0..n).map(|i| (x[i], y[i])).collect();
                let lcol = color_to_arr(*color, *alpha);
                if *linestyle != LineStyle::None && *linewidth > 0.0 && lcol[3] > 0.0 {
                    for seg in project_polyline_lonlat_shifted(&lonlat_pts, projection, center_lon)
                    {
                        let pts: Vec<(f64, f64)> = seg
                            .iter()
                            .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                            .collect();
                        if pts.len() >= 2 {
                            sb.b2.push_polyline(&pts, *linewidth, *linestyle, lcol);
                        }
                    }
                }
                if *marker != MarkerShape::None && *markersize > 0.0 {
                    let m_fill = markerfacecolor.unwrap_or(*color);
                    let m_edge = markeredgecolor.filter(|ec| ec.a > 0.0);
                    let m_ew = match (m_edge, *markeredgewidth) {
                        (Some(_), Some(w)) if w.is_finite() && w >= 0.0 => w,
                        (Some(_), _) => sb.theme.patch_linewidth.max(0.8),
                        (None, _) => 0.0,
                    };
                    for &(lon, lat) in &lonlat_pts {
                        if let Some([mx, my]) =
                            project_lonlat_shifted(lon, lat, projection, center_lon)
                            && let Some((px, py)) = mapper.map_point(mx, my)
                        {
                            sb.b2.push_marker(
                                *marker,
                                px,
                                py,
                                *markersize,
                                m_fill,
                                m_edge,
                                m_ew,
                                *alpha,
                            );
                        }
                    }
                }
            }
            SeriesSpec::Scatter {
                x,
                y,
                sizes,
                color,
                c_values,
                colormap,
                vmin,
                vmax,
                marker,
                edgecolor,
                edgewidth,
                alpha,
                ..
            } => {
                if *marker == MarkerShape::None {
                    continue;
                }
                let n = x.len().min(y.len());
                let cmap_ctx = if let Some(cv) = c_values.as_deref() {
                    let cmap = resolve_cmap(
                        sb.spec,
                        colormap.as_deref().unwrap_or(&theme.cmap_sequential),
                    );
                    let (lo, hi) = resolve_vmin_vmax(cv, *vmin, *vmax);
                    Some((cv, cmap, lo, hi))
                } else {
                    None
                };
                let default_area = theme.marker_size * theme.marker_size;
                if sb.options.instanced_markers
                    && let Some(shape_id) = marker_shape_id(*marker)
                {
                    let inst_start = sb.marker_instances.len() as u32;
                    let explicit_ec = edgecolor
                        .map(|ec| color_to_arr(ec, *alpha))
                        .filter(|arr| arr[3] > 0.0);
                    let ec_arr = explicit_ec
                        .filter(|_| edgewidth.is_finite() && *edgewidth > 0.0)
                        .unwrap_or([0.0; 4]);
                    let ew = if ec_arr[3] > 0.0 {
                        *edgewidth as f32
                    } else {
                        0.0
                    };
                    for i in 0..n {
                        let Some([mx, my]) =
                            project_lonlat_shifted(x[i], y[i], projection, center_lon)
                        else {
                            continue;
                        };
                        let Some((px, py)) = mapper.map_point(mx, my) else {
                            continue;
                        };
                        let area = if sizes.is_empty() {
                            default_area
                        } else if sizes.len() == 1 {
                            sizes[0]
                        } else {
                            sizes.get(i).copied().unwrap_or(default_area)
                        };
                        if !area.is_finite() || area <= 0.0 {
                            continue;
                        }
                        let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
                            let v = cv.get(i).copied().unwrap_or(f64::NAN);
                            if !v.is_finite() {
                                continue;
                            }
                            cmap.sample(norm.normalize(v, lo, hi))
                        } else {
                            *color
                        };
                        let raw_fill = color_to_arr(pt_col, *alpha);
                        let eff_fill = if marker.is_stroke_only()
                            && let Some(ec) = explicit_ec
                        {
                            ec
                        } else {
                            raw_fill
                        };
                        sb.marker_instances.push(MarkerInstance {
                            cx: px as f32,
                            cy: py as f32,
                            radius: (0.5 * area.sqrt()) as f32,
                            shape_id,
                            fill_color: eff_fill,
                            edge_color: ec_arr,
                            edge_width: ew,
                        });
                    }
                    let inst_end = sb.marker_instances.len() as u32;
                    sb.push_marker_instances(Some(pb), inst_start, inst_end);
                } else {
                    for i in 0..n {
                        let Some([mx, my]) =
                            project_lonlat_shifted(x[i], y[i], projection, center_lon)
                        else {
                            continue;
                        };
                        let Some((px, py)) = mapper.map_point(mx, my) else {
                            continue;
                        };
                        let area = if sizes.is_empty() {
                            default_area
                        } else if sizes.len() == 1 {
                            sizes[0]
                        } else {
                            sizes.get(i).copied().unwrap_or(default_area)
                        };
                        if !area.is_finite() || area <= 0.0 {
                            continue;
                        }
                        let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
                            let v = cv.get(i).copied().unwrap_or(f64::NAN);
                            if !v.is_finite() {
                                continue;
                            }
                            cmap.sample(norm.normalize(v, lo, hi))
                        } else {
                            *color
                        };
                        sb.b2.push_marker(
                            *marker,
                            px,
                            py,
                            area.sqrt(),
                            pt_col,
                            *edgecolor,
                            *edgewidth,
                            *alpha,
                        );
                    }
                }
            }
            SeriesSpec::Contour {
                x,
                y,
                z,
                nrows,
                ncols,
                levels,
                filled,
                extend,
                colormap,
                vmin,
                vmax,
                linewidth,
                alpha,
                ..
            } => {
                tessellate_geo_contour(
                    &mut sb.b2,
                    sb.spec,
                    x,
                    y,
                    z,
                    *nrows,
                    *ncols,
                    levels,
                    *filled,
                    *extend,
                    colormap,
                    *vmin,
                    *vmax,
                    norm,
                    *linewidth,
                    *alpha,
                    !sb.options.msaa,
                    projection,
                    center_lon,
                    &mapper,
                );
            }
            SeriesSpec::QuadMesh {
                x_edges,
                y_edges,
                z,
                nrows,
                ncols,
                colormap,
                vmin,
                vmax,
                alpha,
                ..
            } => {
                tessellate_geo_quadmesh(
                    &mut sb.b2, sb.spec, x_edges, y_edges, z, *nrows, *ncols, false, colormap,
                    *vmin, *vmax, norm, *alpha, projection, center_lon, &mapper,
                );
            }
            SeriesSpec::Image {
                data,
                nrows,
                ncols,
                extent,
                colormap,
                vmin,
                vmax,
                origin_lower,
                alpha,
                ..
            } => {
                if *nrows > 0 && *ncols > 0 && nrows.checked_mul(*ncols) == Some(data.len()) {
                    let [xmin, xmax, ymin, ymax] =
                        extent.unwrap_or([-0.5, *ncols as f64 - 0.5, -0.5, *nrows as f64 - 0.5]);
                    let x_edges: Vec<f64> = (0..=*ncols)
                        .map(|c| xmin + (c as f64 / *ncols as f64) * (xmax - xmin))
                        .collect();
                    let y_edges: Vec<f64> = (0..=*nrows)
                        .map(|r| ymin + (r as f64 / *nrows as f64) * (ymax - ymin))
                        .collect();
                    tessellate_geo_quadmesh(
                        &mut sb.b2,
                        sb.spec,
                        &x_edges,
                        &y_edges,
                        data,
                        *nrows,
                        *ncols,
                        !*origin_lower,
                        colormap,
                        *vmin,
                        *vmax,
                        norm,
                        *alpha,
                        projection,
                        center_lon,
                        &mapper,
                    );
                }
            }
            SeriesSpec::Quiver {
                x,
                y,
                u,
                v,
                color,
                scale,
                linewidth,
                head_length,
                head_width,
                alpha,
                ..
            } => {
                let n = x.len().min(y.len()).min(u.len()).min(v.len());
                let col = color_to_arr(*color, *alpha);
                let mut max_mag = 0.0_f64;
                for i in 0..n {
                    if u[i].is_finite() && v[i].is_finite() {
                        max_mag = max_mag.max(u[i].hypot(v[i]));
                    }
                }
                if max_mag > 0.0 && col[3] > 0.0 {
                    let target_max_pt = (pb.width.min(pb.height)
                        / ((n as f64).sqrt().max(2.0) * 1.4))
                        .clamp(10.0, 26.0);
                    for i in 0..n {
                        if !u[i].is_finite() || !v[i].is_finite() {
                            continue;
                        }
                        let mag = u[i].hypot(v[i]);
                        if mag <= 1e-12 {
                            continue;
                        }
                        let Some([mx0, my0]) =
                            project_lonlat_shifted(x[i], y[i], projection, center_lon)
                        else {
                            continue;
                        };
                        let Some((px, py)) = mapper.map_point(mx0, my0) else {
                            continue;
                        };
                        let step = scale.unwrap_or(0.5 / mag);
                        let lon1 = x[i] + u[i] * step;
                        let lat1 = (y[i] + v[i] * step).clamp(-89.9, 89.9);
                        let Some([mx1, my1]) =
                            project_lonlat_shifted(lon1, lat1, projection, center_lon)
                        else {
                            continue;
                        };
                        let Some((ex, ey)) = mapper.map_point(mx1, my1) else {
                            continue;
                        };
                        let dx = ex - px;
                        let dy = ey - py;
                        let dir_len = dx.hypot(dy);
                        if dir_len < 1e-4 {
                            continue;
                        }
                        let (tx, ty) = if scale.is_some() {
                            (ex, ey)
                        } else {
                            let desired = (mag / max_mag) * target_max_pt;
                            (px + (dx / dir_len) * desired, py + (dy / dir_len) * desired)
                        };
                        push_arrow_2d(
                            &mut sb.b2,
                            px,
                            py,
                            tx,
                            ty,
                            *linewidth,
                            *head_length,
                            *head_width,
                            col,
                        );
                    }
                }
            }
            SeriesSpec::Barbs {
                x,
                y,
                u,
                v,
                color,
                length_pt,
                linewidth,
                alpha,
                ..
            } => {
                tessellate_geo_barbs(
                    &mut sb.b2, x, y, u, v, *color, *length_pt, *linewidth, *alpha, projection,
                    center_lon, &mapper,
                );
            }
            SeriesSpec::StreamPlot {
                x,
                y,
                u,
                v,
                nrows,
                ncols,
                density,
                color,
                colormap,
                linewidth,
                arrow_size,
                alpha,
                ..
            } => {
                tessellate_geo_streamplot(
                    &mut sb.b2,
                    sb.spec,
                    x,
                    y,
                    u,
                    v,
                    *nrows,
                    *ncols,
                    *density,
                    *color,
                    colormap.as_deref(),
                    *linewidth,
                    *arrow_size,
                    *alpha,
                    norm,
                    projection,
                    center_lon,
                    &mapper,
                    theme,
                );
            }
            SeriesSpec::FillBetween {
                x,
                y1,
                y2,
                color,
                alpha,
                edgecolor,
                edgewidth,
                hatch,
                ..
            } => {
                tessellate_geo_fill_between(
                    &mut sb.b2,
                    x,
                    y1,
                    y2,
                    *color,
                    *alpha,
                    *edgecolor,
                    *edgewidth,
                    effective_hatch(*hatch, ax.config.hatch),
                    projection,
                    center_lon,
                    &mapper,
                    theme,
                );
            }
            SeriesSpec::TriContour {
                x,
                y,
                z,
                triangles,
                levels,
                filled,
                colormap,
                vmin,
                vmax,
                linewidth,
                alpha,
                ..
            } => {
                tessellate_geo_tricontour(
                    &mut sb.b2,
                    sb.spec,
                    x,
                    y,
                    z,
                    triangles.as_deref(),
                    levels,
                    *filled,
                    colormap,
                    *vmin,
                    *vmax,
                    norm,
                    *linewidth,
                    *alpha,
                    projection,
                    center_lon,
                    &mapper,
                );
            }
            _ => {}
        }
    }

    // 4b. Non-polygon lon/lat patches (HLine, VLine, Circle) on top of overlays
    for patch in &ax.patches {
        match patch {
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
                if cx.is_finite() && cy.is_finite() && radius.is_finite() && *radius > 0.0 {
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
                    let fill_col = color_to_arr(*facecolor, *alpha);
                    let edge_col = edgecolor
                        .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                        .map(|c| (color_to_arr(c, *alpha), *edgewidth));
                    tessellate_geo_polygon_ring(sb, &lonlat, fill_col, edge_col);
                }
            }
            PatchSpec::HLine {
                y,
                color,
                linewidth,
                linestyle,
                alpha,
                ..
            } => {
                let col = color_to_arr(*color, *alpha);
                if *linewidth > 0.0 && col[3] > 0.0 && *linestyle != LineStyle::None {
                    let pts: Vec<(f64, f64)> = (-180..=180)
                        .step_by(4)
                        .map(|lon| (lon as f64, *y))
                        .collect();
                    for seg in project_polyline_lonlat_shifted(&pts, projection, center_lon) {
                        let mapped: Vec<(f64, f64)> = seg
                            .iter()
                            .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                            .collect();
                        if mapped.len() >= 2 {
                            sb.b2.push_polyline(&mapped, *linewidth, *linestyle, col);
                        }
                    }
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
                let col = color_to_arr(*color, *alpha);
                if *linewidth > 0.0 && col[3] > 0.0 && *linestyle != LineStyle::None {
                    let pts: Vec<(f64, f64)> =
                        (-85..=85).step_by(3).map(|lat| (*x, lat as f64)).collect();
                    for seg in project_polyline_lonlat_shifted(&pts, projection, center_lon) {
                        let mapped: Vec<(f64, f64)> = seg
                            .iter()
                            .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                            .collect();
                        if mapped.len() >= 2 {
                            sb.b2.push_polyline(&mapped, *linewidth, *linestyle, col);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // 5. Stroke projection boundary crisp on top
    if boundary_px.len() >= 2 {
        let geo_edge_col = ax
            .config
            .x_color
            .or(ax.config.y_color)
            .unwrap_or(theme.axes_edgecolor);
        sb.b2.push_solid_polyline(
            &boundary_px,
            theme.axes_linewidth,
            color_to_arr(geo_edge_col, 1.0),
        );
    }
    sb.flush_2d();

    // 6. Optional meridian / parallel tick labels around the map boundary
    if params.show_labels
        || params.show_lon_labels == Some(true)
        || params.show_lat_labels == Some(true)
    {
        let emit_lon = params.show_lon_labels.unwrap_or(params.show_labels);
        let emit_lat = params.show_lat_labels.unwrap_or(params.show_labels);
        let ticks = geo_tick_labels(
            projection,
            center_lon,
            lon_step,
            lat_step,
            params.lonlim,
            params.latlim,
            params.boundinglat,
            params.dms,
        );
        let fs = (theme.tick_label_size * 0.92).max(6.5);
        let pad = (theme.tick_major_pad + 2.5).max(4.0);
        let polar_center_px =
            if projection.is_polar() && params.lonlim.is_none() && params.latlim.is_none() {
                mapper.map_point(0.0, 0.0)
            } else {
                None
            };
        let collapses_poles = matches!(
            projection,
            GeoProjection::Mollweide
                | GeoProjection::Hammer
                | GeoProjection::Aitoff
                | GeoProjection::Sinusoidal
                | GeoProjection::InterruptedGoodeHomolosine { .. }
                | GeoProjection::Polyconic { .. }
                | GeoProjection::Bonne { .. }
        ) && params.lonlim.is_none()
            && params.latlim.is_none();
        let mut placed_geo_labels: Vec<(f64, f64, f64, f64)> = Vec::new();
        for tick in ticks {
            if tick.is_lon && !emit_lon {
                continue;
            }
            if !tick.is_lon && !emit_lat {
                continue;
            }
            // Match UltraPlot default (`lonlabels='b', latlabels='l'`): keep bottom/left on non-polar maps
            // so top titles and right-side colorbars never collide with geo tick labels.
            if polar_center_px.is_none() && (tick.side == 1 || tick.side == 3) {
                continue;
            }
            if tick.label.is_empty() {
                continue;
            }
            let Some((px, py)) = mapper.map_point(tick.x, tick.y) else {
                continue;
            };
            let (tw, th) = estimate_text_size(&tick.label, fs, false);
            let (x_pt, y_pt, align) = if let Some((cx, cy)) = polar_center_px {
                let dx = px - cx;
                let dy = py - cy;
                let dist = dx.hypot(dy).max(1e-6);
                let ux = dx / dist;
                let uy = dy / dist;
                let align = if ux > 0.3 {
                    TextAlign::Left
                } else if ux < -0.3 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                (px + ux * pad, py + uy * (pad + 0.35 * th), align)
            } else if collapses_poles && tick.is_lon {
                (px, py + 0.5 * th + 2.0, TextAlign::Center)
            } else {
                match tick.side {
                    0 => (px, py + pad + 0.5 * th, TextAlign::Center),
                    1 => (px, py - pad - 0.5 * th, TextAlign::Center),
                    2 => (px - pad, py, TextAlign::Right),
                    3 => (px + pad, py, TextAlign::Left),
                    _ => (px, py, TextAlign::Center),
                }
            };
            let (x0, x1) = match align {
                TextAlign::Left => (x_pt, x_pt + tw),
                TextAlign::Right => (x_pt - tw, x_pt),
                TextAlign::Center => (x_pt - 0.5 * tw, x_pt + 0.5 * tw),
            };
            let (y0, y1) = (y_pt - 0.55 * th, y_pt + 0.55 * th);
            if placed_geo_labels.iter().any(|&(ox0, oy0, ox1, oy1)| {
                x0 < ox1 + 3.0 && x1 + 3.0 > ox0 && y0 < oy1 + 2.0 && y1 + 2.0 > oy0
            }) {
                continue;
            }
            placed_geo_labels.push((x0, y0, x1, y1));
            let geo_tick_col = if tick.is_lon {
                ax.config.x_color.unwrap_or(theme.tick_color)
            } else {
                ax.config.y_color.unwrap_or(theme.tick_color)
            };
            sb.labels.push(TextLabel {
                text: tick.label,
                x_pt,
                y_pt,
                font_size_pt: fs,
                weight: FontWeight::Normal,
                color: geo_tick_col,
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

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn tessellate_geo_quadmesh(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    x_edges: &[f64],
    y_edges: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    flip_y: bool,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    norm: &ColorNorm,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    if nrows == 0
        || ncols == 0
        || x_edges.len() != ncols + 1
        || y_edges.len() != nrows + 1
        || nrows.checked_mul(ncols) != Some(z.len())
    {
        return;
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return;
    }
    let cmap = resolve_cmap(spec, colormap);
    let (lo, hi) = resolve_vmin_vmax(z, vmin, vmax);

    let max_dim = 360usize;
    let step_r = (nrows / max_dim).max(1);
    let step_c = (ncols / max_dim).max(1);
    let mut r_edges_idx: Vec<usize> = (0..nrows).step_by(step_r).collect();
    r_edges_idx.push(nrows);
    let mut c_edges_idx: Vec<usize> = (0..ncols).step_by(step_c).collect();
    c_edges_idx.push(ncols);

    let sr = r_edges_idx.len();
    let sc = c_edges_idx.len();
    let mut grid: Vec<Option<([f64; 2], (f64, f64))>> = Vec::with_capacity(sr * sc);
    for &re in &r_edges_idx {
        let lat = y_edges[re];
        for &ce in &c_edges_idx {
            let lon = x_edges[ce];
            if !lon.is_finite() || !lat.is_finite() {
                grid.push(None);
                continue;
            }
            if let Some([mx, my]) = project_lonlat_shifted(lon, lat, projection, center_lon)
                && let Some(sp) = mapper.map_point(mx, my)
            {
                grid.push(Some(([mx, my], sp)));
            } else {
                grid.push(None);
            }
        }
    }

    let (bxmin, bxmax, bymin, bymax) = projection_bounds(projection);
    let jump_x = 0.45 * (bxmax - bxmin).abs().max(1e-9);
    let jump_y = 0.45 * (bymax - bymin).abs().max(1e-9);
    let no_jump = |a: [f64; 2], b: [f64; 2]| -> bool {
        (a[0] - b[0]).abs() <= jump_x && (a[1] - b[1]).abs() <= jump_y
    };

    for ri in 0..(sr - 1) {
        let r0 = r_edges_idx[ri];
        let r1 = r_edges_idx[ri + 1];
        let r_mid_raw = r0 + (r1 - r0) / 2;
        let r_mid = if flip_y {
            nrows - 1 - r_mid_raw.min(nrows - 1)
        } else {
            r_mid_raw.min(nrows - 1)
        };
        for ci in 0..(sc - 1) {
            let c0 = c_edges_idx[ci];
            let c1 = c_edges_idx[ci + 1];
            let c_mid = (c0 + (c1 - c0) / 2).min(ncols - 1);
            let val = z[r_mid * ncols + c_mid];
            if !val.is_finite() {
                continue;
            }
            let (Some((m00, s00)), Some((m10, s10)), Some((m11, s11)), Some((m01, s01))) = (
                grid[ri * sc + ci],
                grid[ri * sc + (ci + 1)],
                grid[(ri + 1) * sc + (ci + 1)],
                grid[(ri + 1) * sc + ci],
            ) else {
                continue;
            };
            if !no_jump(m00, m10) || !no_jump(m10, m11) || !no_jump(m11, m01) || !no_jump(m01, m00)
            {
                continue;
            }
            let col = color_to_arr(cmap.sample(norm.normalize(val, lo, hi)), eff_alpha);
            b2.push_quad(s00, s10, s11, s01, col);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_geo_contour(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    levels: &[f64],
    filled: bool,
    extend: ColorbarExtend,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    norm: &ColorNorm,
    linewidth: f64,
    alpha: f32,
    fast_lod: bool,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    if nrows < 2 || ncols < 2 || nrows.checked_mul(ncols) != Some(z.len()) {
        return;
    }
    let is_1d = x.len() == ncols && y.len() == nrows;
    let is_2d = x.len() == z.len() && y.len() == z.len();
    if !is_1d && !is_2d {
        return;
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return;
    }

    let cmap = resolve_cmap(spec, colormap);
    let (zmin, zmax) = resolve_vmin_vmax(z, None, None);
    let mut resolved: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved.sort_by(|a, b| a.total_cmp(b));
    resolved.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    if resolved.is_empty() || (filled && resolved.len() < 2) {
        let span = if (zmax - zmin).abs() < 1e-15 {
            1.0
        } else {
            zmax - zmin
        };
        resolved = (0..=8).map(|i| zmin + span * (i as f64 / 8.0)).collect();
    }
    let default_vmin = resolved.first().copied().unwrap_or(zmin);
    let default_vmax = resolved.last().copied().unwrap_or(zmax);
    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

    if filled {
        let n_bands = resolved.len().saturating_sub(1);
        if n_bands == 0 {
            return;
        }
        let first_level = resolved[0];
        let last_level = resolved[n_bands];
        let span_pad = (zmax - zmin)
            .abs()
            .max((last_level - first_level).abs())
            .max(1.0)
            * 1e3
            + 1e6;
        let extend_min = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
        let extend_max = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
        let lo_sentinel = zmin.min(first_level) - span_pad;
        let hi_sentinel = zmax.max(last_level) + span_pad;
        let under_col = color_to_arr(cmap.sample(0.0), eff_alpha);
        let over_col = color_to_arr(cmap.sample(1.0), eff_alpha);
        let has_under = extend_min && zmin < first_level && under_col[3] > 0.0;
        let has_over = extend_max && zmax > last_level && over_col[3] > 0.0;

        let band_colors: Vec<[f32; 4]> = (0..n_bands)
            .map(|b| {
                let mid = 0.5 * (resolved[b] + resolved[b + 1]);
                color_to_arr(cmap.sample(norm.normalize(mid, lo, hi)), eff_alpha)
            })
            .collect();

        let max_dim = if fast_lod { 120usize } else { 220usize };
        let step_r = (nrows / max_dim).max(1);
        let step_c = (ncols / max_dim).max(1);
        let mut row_idx: Vec<usize> = (0..nrows).step_by(step_r).collect();
        if *row_idx.last().unwrap_or(&0) != nrows - 1 {
            row_idx.push(nrows - 1);
        }
        let mut col_idx: Vec<usize> = (0..ncols).step_by(step_c).collect();
        if *col_idx.last().unwrap_or(&0) != ncols - 1 {
            col_idx.push(ncols - 1);
        }
        let sr = row_idx.len();
        let sc = col_idx.len();

        let mut grid: Vec<Option<([f64; 2], [f64; 2], f64)>> = Vec::with_capacity(sr * sc);
        for &r in &row_idx {
            for &c in &col_idx {
                let idx = r * ncols + c;
                let v = z[idx];
                let (lon, lat) = if is_1d {
                    (x[c], y[r])
                } else {
                    (x[idx], y[idx])
                };
                if v.is_finite()
                    && lon.is_finite()
                    && lat.is_finite()
                    && let Some([mx, my]) = project_lonlat_shifted(lon, lat, projection, center_lon)
                    && let Some((sx, sy)) = mapper.map_point(mx, my)
                {
                    grid.push(Some(([mx, my], [sx, sy], v)));
                } else {
                    grid.push(None);
                }
            }
        }

        let (bxmin, bxmax, bymin, bymax) = projection_bounds(projection);
        let jump_x = 0.45 * (bxmax - bxmin).abs().max(1e-9);
        let jump_y = 0.45 * (bymax - bymin).abs().max(1e-9);
        let no_jump = |a: [f64; 2], b: [f64; 2]| -> bool {
            (a[0] - b[0]).abs() <= jump_x && (a[1] - b[1]).abs() <= jump_y
        };

        let mut poly_pts = [(0.0_f64, 0.0_f64); 8];
        for r in 0..(sr - 1) {
            for c in 0..(sc - 1) {
                let (
                    Some((m0, p0, v0)),
                    Some((m1, p1, v1)),
                    Some((m2, p2, v2)),
                    Some((m3, p3, v3)),
                ) = (
                    grid[r * sc + c],
                    grid[r * sc + (c + 1)],
                    grid[(r + 1) * sc + (c + 1)],
                    grid[(r + 1) * sc + c],
                )
                else {
                    continue;
                };
                if !no_jump(m0, m1) || !no_jump(m1, m2) || !no_jump(m2, m3) || !no_jump(m3, m0) {
                    continue;
                }
                let tris = [
                    [(p0, v0), (p1, v1), (p2, v2)],
                    [(p0, v0), (p2, v2), (p3, v3)],
                ];
                for tri in &tris {
                    let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                    let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                    if has_under && tmin < first_level {
                        let count =
                            clip_tri_to_band_stack(tri, lo_sentinel, first_level, &mut poly_pts);
                        if count >= 3 {
                            b2.push_convex_poly(&poly_pts[..count], under_col);
                        }
                    }
                    for (b, &col) in band_colors.iter().enumerate() {
                        if col[3] <= 0.0 {
                            continue;
                        }
                        let blo = resolved[b];
                        let bhi = resolved[b + 1];
                        if tmax < blo || tmin > bhi {
                            continue;
                        }
                        let count = clip_tri_to_band_stack(tri, blo, bhi, &mut poly_pts);
                        if count >= 3 {
                            b2.push_convex_poly(&poly_pts[..count], col);
                        }
                    }
                    if has_over && tmax > last_level {
                        let count =
                            clip_tri_to_band_stack(tri, last_level, hi_sentinel, &mut poly_pts);
                        if count >= 3 {
                            b2.push_convex_poly(&poly_pts[..count], over_col);
                        }
                    }
                }
            }
        }
    } else {
        let contours = compute_contours(x, y, z, nrows, ncols, &resolved);
        let lw = if linewidth.is_finite() {
            linewidth.max(0.5)
        } else {
            0.8
        };
        for cl in contours {
            let col = color_to_arr(cmap.sample(norm.normalize(cl.level, lo, hi)), eff_alpha);
            if col[3] <= 0.0 {
                continue;
            }
            for poly in &cl.polylines {
                let ll: Vec<(f64, f64)> = poly.iter().map(|&[a, b]| (a, b)).collect();
                let segs = match projection {
                    GeoProjection::Orthographic {
                        center_lon: ortho_clon,
                        center_lat: ortho_clat,
                    } => crate::tessellate_v3::orthographic_clip_polyline(
                        &ll, ortho_clon, ortho_clat,
                    ),
                    _ => project_polyline_lonlat_shifted(&ll, projection, center_lon),
                };
                for seg in segs {
                    let pts: Vec<(f64, f64)> = seg
                        .iter()
                        .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                        .collect();
                    if pts.len() >= 2 {
                        b2.push_solid_polyline(&pts, lw, col);
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_polar_errorbar(
    sb: &mut SceneBuilder<'_>,
    pb: Rect,
    theta: &[f64],
    r: &[f64],
    xerr: Option<&[f64]>,
    yerr: Option<&[f64]>,
    color: Color,
    linewidth: f64,
    capsize: f64,
    marker: MarkerShape,
    markersize: f64,
    alpha: f32,
    pm: &PolarMapper,
    is_full_circle: bool,
    th_lo_rad: f64,
    th_hi_rad: f64,
) {
    let n = theta.len().min(r.len());
    if n == 0 {
        return;
    }
    let lcol = color_to_arr(color, alpha);
    let lw = if linewidth.is_finite() {
        linewidth.max(0.8)
    } else {
        1.0
    };
    let cap = if capsize.is_finite() {
        capsize.max(0.0)
    } else {
        0.0
    };

    // Optional connecting data line
    if linewidth.is_finite() && linewidth > 0.0 && lcol[3] > 0.0 {
        let mut run = Vec::with_capacity(n);
        for i in 0..n {
            if !is_full_circle && !theta_in_sector(theta[i], th_lo_rad, th_hi_rad) {
                if run.len() >= 2 {
                    sb.b2.push_solid_polyline(&run, linewidth, lcol);
                }
                run.clear();
                continue;
            }
            if let Some(p) = pm.map_polar(theta[i], r[i]) {
                run.push(p);
            } else {
                if run.len() >= 2 {
                    sb.b2.push_solid_polyline(&run, linewidth, lcol);
                }
                run.clear();
            }
        }
        if run.len() >= 2 {
            sb.b2.push_solid_polyline(&run, linewidth, lcol);
        }
    }

    if lcol[3] > 0.0 {
        for i in 0..n {
            if !theta[i].is_finite() || !r[i].is_finite() {
                continue;
            }
            if !is_full_circle && !theta_in_sector(theta[i], th_lo_rad, th_hi_rad) {
                continue;
            }
            if pm.map_polar(theta[i], r[i]).is_none() {
                continue;
            }
            let ang = pm.display_angle(theta[i]);
            let (sa, ca) = ang.sin_cos();
            let et_x = pm.theta_dir * -sa;
            let et_y = pm.theta_dir * -ca;

            // Radial error whiskers (yerr) along constant theta with perpendicular caps
            if let Some(ye) = yerr
                && let Some(&err) = ye.get(i)
                && err.is_finite()
                && err >= 0.0
            {
                let p_lo = pm
                    .map_polar(theta[i], r[i] - err)
                    .or_else(|| pm.map_polar(theta[i], pm.r_min));
                let p_hi = pm.map_polar(theta[i], r[i] + err);
                if let (Some((x0, y0)), Some((x1, y1))) = (p_lo, p_hi) {
                    sb.b2.push_line_segment(x0, y0, x1, y1, lw, lcol);
                    if cap > 0.0 {
                        sb.b2.push_line_segment(
                            x0 - cap * et_x,
                            y0 - cap * et_y,
                            x0 + cap * et_x,
                            y0 + cap * et_y,
                            lw,
                            lcol,
                        );
                        sb.b2.push_line_segment(
                            x1 - cap * et_x,
                            y1 - cap * et_y,
                            x1 + cap * et_x,
                            y1 + cap * et_y,
                            lw,
                            lcol,
                        );
                    }
                }
            }

            // Angular error arcs (xerr) at constant r with radial caps
            if let Some(xe) = xerr
                && let Some(&err) = xe.get(i)
                && err.is_finite()
                && err > 0.0
                && let Some(pr) = pm.r_to_px(r[i])
                && pr > 0.25
                && pr >= pm.inner_r - 1e-6
            {
                let sa0 = pm.display_angle(theta[i] - err);
                let sa1 = pm.display_angle(theta[i] + err);
                let (ta, tb) = if sa0 <= sa1 { (sa0, sa1) } else { (sa1, sa0) };
                let sweep = (tb - ta).abs();
                if sweep >= TAU - 2e-4 {
                    push_circle_outline(&mut sb.b2, pm.cx, pm.cy, pr, 64, lw, lcol);
                } else {
                    let segs = ((sweep / 0.1).ceil() as usize).clamp(4, 64);
                    push_polar_arc(&mut sb.b2, pm.cx, pm.cy, pr, ta, tb, segs, lw, lcol);
                    if cap > 0.0 {
                        let (sta, cta) = ta.sin_cos();
                        let (stb, ctb) = tb.sin_cos();
                        let (x0, y0) = (pm.cx + pr * cta, pm.cy - pr * sta);
                        let (x1, y1) = (pm.cx + pr * ctb, pm.cy - pr * stb);
                        let (er0_x, er0_y) = (cta, -sta);
                        let (er1_x, er1_y) = (ctb, -stb);
                        sb.b2.push_line_segment(
                            x0 - cap * er0_x,
                            y0 - cap * er0_y,
                            x0 + cap * er0_x,
                            y0 + cap * er0_y,
                            lw,
                            lcol,
                        );
                        sb.b2.push_line_segment(
                            x1 - cap * er1_x,
                            y1 - cap * er1_y,
                            x1 + cap * er1_x,
                            y1 + cap * er1_y,
                            lw,
                            lcol,
                        );
                    }
                }
            }
        }
    }

    if marker != MarkerShape::None && markersize.is_finite() && markersize > 0.0 {
        if sb.options.instanced_markers
            && let Some(shape_id) = marker_shape_id(marker)
        {
            let inst_start = sb.marker_instances.len() as u32;
            let fill = color_to_arr(color, alpha);
            let rad = (0.5 * markersize) as f32;
            for i in 0..n {
                if (is_full_circle || theta_in_sector(theta[i], th_lo_rad, th_hi_rad))
                    && let Some((px, py)) = pm.map_polar(theta[i], r[i])
                {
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
            sb.push_marker_instances(Some(pb), inst_start, inst_end);
        } else {
            for i in 0..n {
                if (is_full_circle || theta_in_sector(theta[i], th_lo_rad, th_hi_rad))
                    && let Some((px, py)) = pm.map_polar(theta[i], r[i])
                {
                    sb.b2
                        .push_marker(marker, px, py, markersize, color, None, 0.0, alpha);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_polar_stem(
    sb: &mut SceneBuilder<'_>,
    pb: Rect,
    theta: &[f64],
    r: &[f64],
    baseline: f64,
    line_color: Color,
    marker_color: Color,
    linewidth: f64,
    markersize: f64,
    alpha: f32,
    pm: &PolarMapper,
    is_full_circle: bool,
    th_lo_rad: f64,
    th_hi_rad: f64,
    ang_lo: f64,
    ang_hi: f64,
) {
    let n = theta.len().min(r.len());
    if n == 0 {
        return;
    }
    let lw = if linewidth.is_finite() {
        linewidth.max(0.5)
    } else {
        1.0
    };
    let lcol = color_to_arr(line_color, alpha);

    let base_r = if baseline.is_finite() && pm.map_polar(0.0, baseline).is_some() {
        baseline
    } else {
        pm.r_min
    };

    // Baseline circle or sector arc when baseline lies outside the pole
    if let Some(pr_base) = pm.r_to_px(base_r)
        && pr_base > 0.5
    {
        let base_col = color_to_arr(line_color, (alpha * 0.75).clamp(0.0, 1.0));
        let base_lw = (lw * 0.85).max(0.5);
        if base_col[3] > 0.0 {
            if is_full_circle {
                push_circle_outline(&mut sb.b2, pm.cx, pm.cy, pr_base, 64, base_lw, base_col);
            } else {
                push_polar_arc(
                    &mut sb.b2, pm.cx, pm.cy, pr_base, ang_lo, ang_hi, 48, base_lw, base_col,
                );
            }
        }
    }

    // Radial stems
    if lcol[3] > 0.0 {
        for i in 0..n {
            if !is_full_circle && !theta_in_sector(theta[i], th_lo_rad, th_hi_rad) {
                continue;
            }
            let Some((px, py)) = pm.map_polar(theta[i], r[i]) else {
                continue;
            };
            let Some((bx, by)) = pm.map_polar(theta[i], base_r) else {
                continue;
            };
            sb.b2.push_line_segment(bx, by, px, py, lw, lcol);
        }
    }

    // Tip markers
    if markersize.is_finite() && markersize > 0.0 {
        if sb.options.instanced_markers
            && let Some(shape_id) = marker_shape_id(MarkerShape::Circle)
        {
            let inst_start = sb.marker_instances.len() as u32;
            let fill = color_to_arr(marker_color, alpha);
            let rad = (0.5 * markersize) as f32;
            for i in 0..n {
                if (is_full_circle || theta_in_sector(theta[i], th_lo_rad, th_hi_rad))
                    && let Some((px, py)) = pm.map_polar(theta[i], r[i])
                {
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
            sb.push_marker_instances(Some(pb), inst_start, inst_end);
        } else {
            for i in 0..n {
                if (is_full_circle || theta_in_sector(theta[i], th_lo_rad, th_hi_rad))
                    && let Some((px, py)) = pm.map_polar(theta[i], r[i])
                {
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

fn append_polar_subdivided_edge(
    pts_out: &mut Vec<(f64, f64)>,
    a: (f64, f64),
    b: (f64, f64),
    pm: &PolarMapper,
) -> bool {
    let dtheta = (b.0 - a.0).abs();
    let steps = ((dtheta / 0.15).ceil() as usize).clamp(1, 16);
    for s in 1..=steps {
        let t = s as f64 / steps as f64;
        let th = a.0 + t * (b.0 - a.0);
        let rv = a.1 + t * (b.1 - a.1);
        if let Some(mp) = pm.map_polar(th, rv) {
            pts_out.push(mp);
        } else {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn tessellate_polar_contour(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    theta: &[f64],
    r: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    levels: &[f64],
    filled: bool,
    extend: ColorbarExtend,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    norm: &ColorNorm,
    linewidth: f64,
    alpha: f32,
    pm: &PolarMapper,
    is_full_circle: bool,
    th_lo_rad: f64,
    th_hi_rad: f64,
) {
    if nrows < 2 || ncols < 2 || nrows.checked_mul(ncols) != Some(z.len()) {
        return;
    }
    let is_1d = theta.len() == ncols && r.len() == nrows;
    let is_2d = theta.len() == z.len() && r.len() == z.len();
    if !is_1d && !is_2d {
        return;
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return;
    }

    let cmap = resolve_cmap(spec, colormap);
    let (zmin, zmax) = resolve_vmin_vmax(z, None, None);

    let mut resolved: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved.sort_by(|a, b| a.total_cmp(b));
    resolved.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    if resolved.is_empty() || (filled && resolved.len() < 2) {
        let nice: Vec<f64> = compute_ticks(zmin, zmax, &ScaleKind::Linear, 9)
            .major
            .into_iter()
            .map(|t| t.value)
            .filter(|v| v.is_finite())
            .collect();
        if nice.len() >= 2 {
            resolved = nice;
        } else {
            let n_auto = 8usize;
            let span = if (zmax - zmin).abs() < 1e-15 {
                1.0
            } else {
                zmax - zmin
            };
            resolved = (0..=n_auto)
                .map(|i| zmin + span * (i as f64 / n_auto as f64))
                .collect();
        }
    }

    let default_vmin = resolved.first().copied().unwrap_or(zmin);
    let default_vmax = resolved.last().copied().unwrap_or(zmax);
    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

    if filled {
        let n_inner = resolved.len().saturating_sub(1);
        if n_inner == 0 {
            return;
        }
        let first = resolved[0];
        let last = resolved[n_inner];
        let extend_min = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
        let extend_max = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
        let span_pad = (zmax - zmin).abs().max((last - first).abs()).max(1.0) * 1e3 + 1e6;
        let lo_sentinel = zmin.min(first) - span_pad;
        let hi_sentinel = zmax.max(last) + span_pad;

        let mut bands: Vec<(f64, f64, [f32; 4])> =
            Vec::with_capacity(n_inner + usize::from(extend_min) + usize::from(extend_max));
        if extend_min {
            bands.push((
                lo_sentinel,
                first,
                color_to_arr(cmap.sample(0.0), eff_alpha),
            ));
        }
        for b in 0..n_inner {
            let blo = resolved[b];
            let bhi = resolved[b + 1];
            let mid = 0.5 * (blo + bhi);
            let col = color_to_arr(cmap.sample(norm.normalize(mid, lo, hi)), eff_alpha);
            bands.push((blo, bhi, col));
        }
        if extend_max {
            bands.push((last, hi_sentinel, color_to_arr(cmap.sample(1.0), eff_alpha)));
        }
        let last_band_idx = bands.len() - 1;

        let get_pt = |row: usize, col: usize| -> ([f64; 2], f64) {
            let idx = row * ncols + col;
            let v = z[idx];
            if is_1d {
                ([theta[col], r[row]], v)
            } else {
                ([theta[idx], r[idx]], v)
            }
        };

        let mut poly_buf = [(0.0_f64, 0.0_f64); 8];
        let mut mapped = Vec::with_capacity(32);

        for row in 0..(nrows - 1) {
            for col in 0..(ncols - 1) {
                let (p0, v0) = get_pt(row, col);
                let (p1, v1) = get_pt(row, col + 1);
                let (p2, v2) = get_pt(row + 1, col + 1);
                let (p3, v3) = get_pt(row + 1, col);
                if !v0.is_finite()
                    || !v1.is_finite()
                    || !v2.is_finite()
                    || !v3.is_finite()
                    || !p0[0].is_finite()
                    || !p0[1].is_finite()
                    || !p1[0].is_finite()
                    || !p1[1].is_finite()
                    || !p2[0].is_finite()
                    || !p2[1].is_finite()
                    || !p3[0].is_finite()
                    || !p3[1].is_finite()
                {
                    continue;
                }
                if !is_full_circle
                    && !theta_in_sector(p0[0], th_lo_rad, th_hi_rad)
                    && !theta_in_sector(p1[0], th_lo_rad, th_hi_rad)
                    && !theta_in_sector(p2[0], th_lo_rad, th_hi_rad)
                    && !theta_in_sector(p3[0], th_lo_rad, th_hi_rad)
                {
                    continue;
                }

                let tris = [
                    [(p0, v0), (p1, v1), (p2, v2)],
                    [(p0, v0), (p2, v2), (p3, v3)],
                ];
                for tri in &tris {
                    let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                    let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                    for (b, &(blo, bhi, band_col)) in bands.iter().enumerate() {
                        if band_col[3] <= 0.0 {
                            continue;
                        }
                        if extend_min && b == 0 {
                            if tmin >= first {
                                continue;
                            }
                        } else if extend_max && b == last_band_idx {
                            if tmax <= last {
                                continue;
                            }
                        } else if tmax < blo || tmin > bhi {
                            continue;
                        }
                        let count = clip_tri_to_band_stack(tri, blo, bhi, &mut poly_buf);
                        if count < 3 {
                            continue;
                        }
                        mapped.clear();
                        let Some(first_pt) = pm.map_polar(poly_buf[0].0, poly_buf[0].1) else {
                            continue;
                        };
                        mapped.push(first_pt);
                        let mut all_ok = true;
                        for k in 0..count {
                            let a = poly_buf[k];
                            let b_pt = poly_buf[(k + 1) % count];
                            if !append_polar_subdivided_edge(&mut mapped, a, b_pt, pm) {
                                all_ok = false;
                                break;
                            }
                        }
                        if all_ok && mapped.len() >= 3 {
                            push_polygon_ear_clip(b2, &mapped, band_col);
                        }
                    }
                }
            }
        }
    } else {
        let contour_levels = compute_contours(theta, r, z, nrows, ncols, &resolved);
        let lw = if linewidth.is_finite() {
            linewidth.max(0.5)
        } else {
            0.8
        };
        let neg_dashed = colormap.starts_with("__mono_dash_");
        let mut run = Vec::new();
        for cl in contour_levels {
            let col = color_to_arr(cmap.sample(norm.normalize(cl.level, lo, hi)), eff_alpha);
            if col[3] <= 0.0 {
                continue;
            }
            let ls = if neg_dashed && cl.level < 0.0 {
                LineStyle::Dashed
            } else {
                LineStyle::Solid
            };
            for poly in &cl.polylines {
                if poly.len() < 2 {
                    continue;
                }
                run.clear();
                let mut prev_raw: Option<(f64, f64)> = None;
                for &[th, rv] in poly {
                    if !is_full_circle && !theta_in_sector(th, th_lo_rad, th_hi_rad) {
                        if run.len() >= 2 {
                            b2.push_polyline(&run, lw, ls, col);
                        }
                        run.clear();
                        prev_raw = None;
                        continue;
                    }
                    if let Some(mp) = pm.map_polar(th, rv) {
                        if let Some((pth, prv)) = prev_raw {
                            let steps = (((th - pth).abs() / 0.15).ceil() as usize).clamp(1, 16);
                            for s in 1..=steps {
                                let t = s as f64 / steps as f64;
                                if let Some(sp) =
                                    pm.map_polar(pth + t * (th - pth), prv + t * (rv - prv))
                                {
                                    run.push(sp);
                                }
                            }
                        } else {
                            run.push(mp);
                        }
                        prev_raw = Some((th, rv));
                    } else {
                        if run.len() >= 2 {
                            b2.push_polyline(&run, lw, ls, col);
                        }
                        run.clear();
                        prev_raw = None;
                    }
                }
                if run.len() >= 2 {
                    b2.push_polyline(&run, lw, ls, col);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_polar_quiver(
    b2: &mut MeshBuilder2D,
    theta: &[f64],
    r: &[f64],
    u: &[f64],
    v: &[f64],
    color: Color,
    scale: Option<f64>,
    linewidth: f64,
    head_length: f64,
    head_width: f64,
    alpha: f32,
    pm: &PolarMapper,
    is_full_circle: bool,
    th_lo_rad: f64,
    th_hi_rad: f64,
) {
    let n = theta.len().min(r.len()).min(u.len()).min(v.len());
    if n == 0 {
        return;
    }
    let col = color_to_arr(color, alpha);
    if col[3] <= 0.0 {
        return;
    }

    let mut max_mag = 0.0_f64;
    for i in 0..n {
        if u[i].is_finite() && v[i].is_finite() {
            max_mag = max_mag.max(u[i].hypot(v[i]));
        }
    }
    if max_mag <= 0.0 {
        return;
    }

    let target_max_pt = ((2.0 * pm.outer_r) / ((n as f64).sqrt().max(2.0) * 1.4)).clamp(10.0, 26.0);
    let lw = if linewidth.is_finite() {
        linewidth.max(0.6)
    } else {
        1.0
    };
    let r_span = (pm.r_max - pm.r_origin).abs().max(1e-12);
    let r_px_per_unit = pm.outer_r / r_span;

    for i in 0..n {
        if !u[i].is_finite() || !v[i].is_finite() {
            continue;
        }
        if !is_full_circle && !theta_in_sector(theta[i], th_lo_rad, th_hi_rad) {
            continue;
        }
        let Some((px, py)) = pm.map_polar(theta[i], r[i]) else {
            continue;
        };

        let ang = pm.display_angle(theta[i]);
        let (sa, ca) = ang.sin_cos();
        let er = (ca, -sa);
        let et = (pm.theta_dir * -sa, pm.theta_dir * -ca);

        let (tx, ty) = if let Some(s) = scale.filter(|s| s.is_finite() && *s > 0.0) {
            if let Some((ex, ey)) = pm.map_polar(theta[i] + u[i] * s, r[i] + v[i] * s)
                && (ex - px).hypot(ey - py) > 1e-3
            {
                (ex, ey)
            } else {
                let factor = s * r_px_per_unit;
                (
                    px + (u[i] * et.0 + v[i] * er.0) * factor,
                    py + (u[i] * et.1 + v[i] * er.1) * factor,
                )
            }
        } else {
            let factor = target_max_pt / max_mag;
            (
                px + (u[i] * et.0 + v[i] * er.0) * factor,
                py + (u[i] * et.1 + v[i] * er.1) * factor,
            )
        };

        push_arrow_2d(b2, px, py, tx, ty, lw, head_length, head_width, col);
    }
}

#[inline]
fn geo_local_tangent(
    lon: f64,
    lat: f64,
    sx: f64,
    sy: f64,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) -> ((f64, f64), (f64, f64)) {
    let eps = 0.05;
    let dl = if lon + eps > 180.0 { -eps } else { eps };
    let da = if lat + eps > 89.5 { -eps } else { eps };
    let ex_dir = project_lonlat_shifted(lon + dl, lat, projection, center_lon)
        .and_then(|p| mapper.map_point(p[0], p[1]))
        .map(|(px, py)| {
            let sign = dl.signum();
            let dx = (px - sx) * sign;
            let dy = (py - sy) * sign;
            let l = dx.hypot(dy).max(1e-9);
            (dx / l, dy / l)
        })
        .unwrap_or((1.0, 0.0));
    let ny_dir = project_lonlat_shifted(lon, lat + da, projection, center_lon)
        .and_then(|p| mapper.map_point(p[0], p[1]))
        .map(|(px, py)| {
            let sign = da.signum();
            let dx = (px - sx) * sign;
            let dy = (py - sy) * sign;
            let l = dx.hypot(dy).max(1e-9);
            (dx / l, dy / l)
        })
        .unwrap_or((0.0, -1.0));
    (ex_dir, ny_dir)
}

#[allow(clippy::too_many_arguments)]
fn tessellate_geo_barbs(
    b2: &mut MeshBuilder2D,
    lon: &[f64],
    lat: &[f64],
    u: &[f64],
    v: &[f64],
    color: Color,
    length_pt: f64,
    linewidth: f64,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    let n = lon.len().min(lat.len()).min(u.len()).min(v.len());
    if n == 0 {
        return;
    }
    let col = color_to_arr(color, alpha);
    if col[3] <= 0.0 {
        return;
    }
    let len_pt = if length_pt.is_finite() {
        length_pt.max(6.0)
    } else {
        15.0
    };
    let lw = if linewidth.is_finite() {
        linewidth.max(0.5)
    } else {
        0.8
    };

    for i in 0..n {
        if !u[i].is_finite() || !v[i].is_finite() {
            continue;
        }
        let Some([p0x, p0y]) = project_lonlat_shifted(lon[i], lat[i], projection, center_lon)
        else {
            continue;
        };
        let Some((px, py)) = mapper.map_point(p0x, p0y) else {
            continue;
        };

        let speed = u[i].hypot(v[i]);
        if !speed.is_finite() {
            continue;
        }
        let units = (speed / 5.0).round().clamp(0.0, 200.0) as usize;

        if units == 0 {
            let r = (len_pt * 0.16).clamp(1.8, 3.5);
            push_circle_outline(b2, px, py, r, 24, lw, col);
            continue;
        }

        let (ex_dir, ny_dir) =
            geo_local_tangent(lon[i], lat[i], px, py, projection, center_lon, mapper);
        let wx = u[i] * ex_dir.0 + v[i] * ny_dir.0;
        let wy = u[i] * ex_dir.1 + v[i] * ny_dir.1;
        let wlen = wx.hypot(wy);
        if wlen < 1e-12 || !wlen.is_finite() {
            continue;
        }
        let dx = wx / wlen;
        let dy = wy / wlen;
        // Shaft extends from station into the wind (-dx, -dy); barbs sit on the left of wind.
        let sx = -dx;
        let sy = -dy;
        let bx_dir = dy;
        let by_dir = -dx;

        let tip_x = px + sx * len_pt;
        let tip_y = py + sy * len_pt;
        b2.push_line_segment(px, py, tip_x, tip_y, lw, col);

        let n50 = units / 10;
        let rem = units % 10;
        let n10 = rem / 2;
        let n5 = rem % 2;

        let barb_len = len_pt * 0.40;
        let slant = len_pt * 0.14;
        let total_weight = n50 as f64 * 1.6 + (n10 + n5) as f64;
        let unit_step = if total_weight > 0.0 {
            (len_pt * 0.14).min((len_pt * 0.76) / total_weight)
        } else {
            len_pt * 0.14
        };

        let mut cursor = len_pt;
        for _ in 0..n50 {
            let pos2 = (cursor - 1.3 * unit_step).max(0.0);
            let b1x = px + sx * cursor;
            let b1y = py + sy * cursor;
            let b2x = px + sx * pos2;
            let b2y = py + sy * pos2;
            let apx = b1x + sx * slant + bx_dir * barb_len;
            let apy = b1y + sy * slant + by_dir * barb_len;
            b2.push_convex_poly(&[(b1x, b1y), (b2x, b2y), (apx, apy)], col);
            cursor = (pos2 - 0.3 * unit_step).max(0.0);
        }

        for _ in 0..n10 {
            let bx = px + sx * cursor;
            let by = py + sy * cursor;
            let fx = bx + sx * slant + bx_dir * barb_len;
            let fy = by + sy * slant + by_dir * barb_len;
            b2.push_line_segment(bx, by, fx, fy, lw, col);
            cursor = (cursor - unit_step).max(0.0);
        }

        if n5 == 1 {
            let pos = if n50 == 0 && n10 == 0 {
                0.82 * len_pt
            } else {
                cursor
            };
            let bx = px + sx * pos;
            let by = py + sy * pos;
            let fx = bx + sx * (0.5 * slant) + bx_dir * (0.5 * barb_len);
            let fy = by + sy * (0.5 * slant) + by_dir * (0.5 * barb_len);
            b2.push_line_segment(bx, by, fx, fy, lw, col);
        }
    }
}

fn project_geo_polyline_with_speeds(
    pts: &[[f64; 2]],
    speeds: &[f64],
    projection: GeoProjection,
    center_lon: f64,
) -> Vec<Vec<([f64; 2], f64)>> {
    if let GeoProjection::Orthographic {
        center_lon: ortho_lon,
        center_lat: ortho_lat,
    } = projection
    {
        if !ortho_lon.is_finite() || !ortho_lat.is_finite() {
            return Vec::new();
        }
        let lon0 = ortho_lon.to_radians();
        let lat0 = ortho_lat.clamp(-90.0, 90.0).to_radians();
        let view_dir = [lat0.cos() * lon0.cos(), lat0.cos() * lon0.sin(), lat0.sin()];
        let east = [-lon0.sin(), lon0.cos(), 0.0];
        let north = [
            -lat0.sin() * lon0.cos(),
            -lat0.sin() * lon0.sin(),
            lat0.cos(),
        ];
        let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let proj = |p: [f64; 3]| [dot3(p, east), dot3(p, north)];
        let horizon = |a: [f64; 3], da: f64, b: [f64; 3], db: f64| -> [f64; 2] {
            let denom = da - db;
            let t = if denom.abs() < 1e-15 {
                0.5
            } else {
                (da / denom).clamp(0.0, 1.0)
            };
            let p = [
                a[0] + t * (b[0] - a[0]),
                a[1] + t * (b[1] - a[1]),
                a[2] + t * (b[2] - a[2]),
            ];
            let q = proj(p);
            let r = q[0].hypot(q[1]);
            if r > 1e-12 {
                [q[0] / r, q[1] / r]
            } else {
                [1.0, 0.0]
            }
        };

        let mut segs: Vec<Vec<([f64; 2], f64)>> = Vec::new();
        let mut cur: Vec<([f64; 2], f64)> = Vec::new();
        for idx in 0..pts.len().saturating_sub(1) {
            let [lon0_p, lat0_p] = pts[idx];
            let [lon1_p, lat1_p] = pts[idx + 1];
            let s0 = speeds.get(idx).copied().unwrap_or(0.0);
            let s1 = speeds.get(idx + 1).copied().unwrap_or(s0);
            if !lon0_p.is_finite()
                || !lat0_p.is_finite()
                || !lon1_p.is_finite()
                || !lat1_p.is_finite()
            {
                if cur.len() >= 2 {
                    segs.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
                continue;
            }
            let pa = lonlat_to_sphere3d(lon0_p, lat0_p, 1.0);
            let pb = lonlat_to_sphere3d(lon1_p, lat1_p, 1.0);
            let da = dot3(pa, view_dir);
            let db = dot3(pb, view_dir);
            if da >= 0.0 && db >= 0.0 {
                if cur.is_empty() {
                    cur.push((proj(pa), s0));
                }
                cur.push((proj(pb), s1));
            } else if da >= 0.0 && db < 0.0 {
                if cur.is_empty() {
                    cur.push((proj(pa), s0));
                }
                let t = if (da - db).abs() < 1e-15 {
                    0.5
                } else {
                    (da / (da - db)).clamp(0.0, 1.0)
                };
                cur.push((horizon(pa, da, pb, db), s0 + t * (s1 - s0)));
                if cur.len() >= 2 {
                    segs.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
            } else if da < 0.0 && db >= 0.0 {
                cur.clear();
                let t = if (da - db).abs() < 1e-15 {
                    0.5
                } else {
                    (da / (da - db)).clamp(0.0, 1.0)
                };
                cur.push((horizon(pa, da, pb, db), s0 + t * (s1 - s0)));
                cur.push((proj(pb), s1));
            } else if cur.len() >= 2 {
                segs.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
        if cur.len() >= 2 {
            segs.push(cur);
        }
        return segs;
    }

    let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax_p - xmin_p).abs().max(1e-9);
    let jump_y = 0.45 * (ymax_p - ymin_p).abs().max(1e-9);
    let mut segs: Vec<Vec<([f64; 2], f64)>> = Vec::new();
    let mut cur: Vec<([f64; 2], f64)> = Vec::new();
    for (idx, &[lon, lat]) in pts.iter().enumerate() {
        let sp = speeds.get(idx).copied().unwrap_or(0.0);
        if let Some(p) = project_lonlat_shifted(lon, lat, projection, center_lon) {
            if let Some(&(prev, _)) = cur.last()
                && ((p[0] - prev[0]).abs() > jump_x || (p[1] - prev[1]).abs() > jump_y)
            {
                if cur.len() >= 2 {
                    segs.push(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
            }
            cur.push((p, sp));
        } else if cur.len() >= 2 {
            segs.push(std::mem::take(&mut cur));
        } else {
            cur.clear();
        }
    }
    if cur.len() >= 2 {
        segs.push(cur);
    }
    segs
}

fn push_geo_stream_arrow(
    b2: &mut MeshBuilder2D,
    mapped: &[(f64, f64)],
    head_len: f64,
    head_hw: f64,
    col: [f32; 4],
) {
    if mapped.len() < 2 || col[3] <= 0.0 {
        return;
    }
    let mid = mapped.len() / 2;
    let (ax, ay) = mapped[mid];
    let prev = mapped[mid.saturating_sub(1)];
    let next = mapped[(mid + 1).min(mapped.len() - 1)];
    let dx = next.0 - prev.0;
    let dy = next.1 - prev.1;
    let len = dx.hypot(dy);
    if len <= 1e-3 || !len.is_finite() {
        return;
    }
    let ux = dx / len;
    let uy = dy / len;
    let perp_x = -uy;
    let perp_y = ux;
    let tip_x = ax + 0.5 * head_len * ux;
    let tip_y = ay + 0.5 * head_len * uy;
    let base_x = ax - 0.5 * head_len * ux;
    let base_y = ay - 0.5 * head_len * uy;
    let bx1 = base_x + perp_x * head_hw;
    let by1 = base_y + perp_y * head_hw;
    let bx2 = base_x - perp_x * head_hw;
    let by2 = base_y - perp_y * head_hw;
    b2.push_convex_poly(&[(tip_x, tip_y), (bx1, by1), (bx2, by2)], col);
}

#[allow(clippy::too_many_arguments)]
fn tessellate_geo_streamplot(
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
    norm: &ColorNorm,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    let streams = compute_streamlines(x, y, u, v, nrows, ncols, density);
    if streams.is_empty() {
        return;
    }
    let cmap = colormap.map(|name| resolve_cmap(spec, name));
    let (smin, smax) = if cmap.is_some() {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for st in &streams {
            for &sp in &st.speeds {
                if sp.is_finite() {
                    lo = lo.min(sp);
                    hi = hi.max(sp);
                }
            }
        }
        if !lo.is_finite() || !hi.is_finite() {
            (0.0, 1.0)
        } else {
            (lo, hi)
        }
    } else {
        (0.0, 1.0)
    };

    let base_col = color.unwrap_or_else(|| theme.cycle.color_at(0));
    let lw = if linewidth.is_finite() {
        linewidth.max(0.5)
    } else {
        1.0
    };
    let draw_arrows = arrow_size.is_finite() && arrow_size > 0.0;
    let head_len = arrow_size.max(3.5);
    let head_hw = 0.42 * head_len;

    for st in &streams {
        if st.points.len() < 2 {
            continue;
        }
        if let Some(ref cm) = cmap {
            let proj_segs =
                project_geo_polyline_with_speeds(&st.points, &st.speeds, projection, center_lon);
            for seg in proj_segs {
                let mut mapped: Vec<(f64, f64, f64)> = Vec::with_capacity(seg.len());
                for (p, sp) in seg {
                    if let Some((mx, my)) = mapper.map_point(p[0], p[1]) {
                        mapped.push((mx, my, sp));
                    }
                }
                if mapped.len() < 2 {
                    continue;
                }
                for w in mapped.windows(2) {
                    let sp = 0.5 * (w[0].2 + w[1].2);
                    let col = color_to_arr(cm.sample(norm.normalize(sp, smin, smax)), alpha);
                    if col[3] > 0.0 {
                        b2.push_line_segment(w[0].0, w[0].1, w[1].0, w[1].1, lw, col);
                    }
                }
                if draw_arrows {
                    let mid = mapped.len() / 2;
                    let acol =
                        color_to_arr(cm.sample(norm.normalize(mapped[mid].2, smin, smax)), alpha);
                    let pts_xy: Vec<(f64, f64)> =
                        mapped.iter().map(|&(mx, my, _)| (mx, my)).collect();
                    push_geo_stream_arrow(b2, &pts_xy, head_len, head_hw, acol);
                }
            }
        } else {
            let pts: Vec<(f64, f64)> = st.points.iter().map(|&[px, py]| (px, py)).collect();
            let proj_segs = if let GeoProjection::Orthographic {
                center_lon: ortho_lon,
                center_lat: ortho_lat,
            } = projection
            {
                orthographic_clip_polyline(&pts, ortho_lon, ortho_lat)
            } else {
                project_polyline_lonlat_shifted(&pts, projection, center_lon)
            };
            let col = color_to_arr(base_col, alpha);
            for seg in proj_segs {
                let mapped: Vec<(f64, f64)> = seg
                    .iter()
                    .filter_map(|&[px, py]| mapper.map_point(px, py))
                    .collect();
                if mapped.len() < 2 {
                    continue;
                }
                if col[3] > 0.0 {
                    b2.push_solid_polyline(&mapped, lw, col);
                    if draw_arrows {
                        push_geo_stream_arrow(b2, &mapped, head_len, head_hw, col);
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_geo_fill_between(
    b2: &mut MeshBuilder2D,
    lon: &[f64],
    lat1: &[f64],
    lat2: &[f64],
    color: Color,
    alpha: f32,
    edgecolor: Option<Color>,
    edgewidth: f64,
    hatch: HatchPattern,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    let n = lon.len().min(lat1.len()).min(lat2.len());
    if n < 2 {
        return;
    }
    let fill_col = color_to_arr(color, alpha);
    let edge_col = edgecolor.map(|ec| color_to_arr(ec, alpha));
    let hatch_col = resolve_hatch_color(color, edgecolor, theme, alpha);

    let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax_p - xmin_p).abs().max(1e-9);
    let jump_y = 0.45 * (ymax_p - ymin_p).abs().max(1e-9);

    let mut run_top: Vec<(f64, f64)> = Vec::new();
    let mut run_bot: Vec<(f64, f64)> = Vec::new();
    let mut prev_proj: Option<([f64; 2], [f64; 2])> = None;

    let flush_run =
        |b2: &mut MeshBuilder2D, top: &mut Vec<(f64, f64)>, bot: &mut Vec<(f64, f64)>| {
            if top.len() >= 2 {
                if fill_col[3] > 0.0 {
                    for i in 0..(top.len() - 1) {
                        b2.push_quad(top[i], top[i + 1], bot[i + 1], bot[i], fill_col);
                    }
                }
                if !hatch.is_none() {
                    let mut poly = Vec::with_capacity(top.len() + bot.len());
                    poly.extend_from_slice(top);
                    poly.extend(bot.iter().rev().copied());
                    push_hatch_polygon(b2, &poly, hatch, hatch_col);
                }
                if let Some(ec) = edge_col
                    && edgewidth.is_finite()
                    && edgewidth > 0.0
                    && ec[3] > 0.0
                {
                    let mut outline = Vec::with_capacity(top.len() + bot.len() + 1);
                    outline.extend_from_slice(top);
                    outline.extend(bot.iter().rev().copied());
                    outline.push(top[0]);
                    b2.push_solid_polyline(&outline, edgewidth, ec);
                }
            }
            top.clear();
            bot.clear();
        };

    for i in 0..n {
        let Some(p1) = project_lonlat_shifted(lon[i], lat1[i], projection, center_lon) else {
            flush_run(b2, &mut run_top, &mut run_bot);
            prev_proj = None;
            continue;
        };
        let Some(p2) = project_lonlat_shifted(lon[i], lat2[i], projection, center_lon) else {
            flush_run(b2, &mut run_top, &mut run_bot);
            prev_proj = None;
            continue;
        };
        if (p1[0] - p2[0]).abs() > jump_x || (p1[1] - p2[1]).abs() > jump_y {
            flush_run(b2, &mut run_top, &mut run_bot);
            prev_proj = None;
            continue;
        }
        let (Some(s1), Some(s2)) = (
            mapper.map_point(p1[0], p1[1]),
            mapper.map_point(p2[0], p2[1]),
        ) else {
            flush_run(b2, &mut run_top, &mut run_bot);
            prev_proj = None;
            continue;
        };
        if let Some((prev1, prev2)) = prev_proj
            && ((p1[0] - prev1[0]).abs() > jump_x
                || (p1[1] - prev1[1]).abs() > jump_y
                || (p2[0] - prev2[0]).abs() > jump_x
                || (p2[1] - prev2[1]).abs() > jump_y)
        {
            flush_run(b2, &mut run_top, &mut run_bot);
        }
        run_top.push(s1);
        run_bot.push(s2);
        prev_proj = Some((p1, p2));
    }
    flush_run(b2, &mut run_top, &mut run_bot);
}

#[allow(clippy::too_many_arguments)]
fn tessellate_geo_tricontour(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    lon: &[f64],
    lat: &[f64],
    z: &[f64],
    triangles: Option<&[[u32; 3]]>,
    levels: &[f64],
    filled: bool,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    norm: &ColorNorm,
    linewidth: f64,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    let n = lon.len().min(lat.len()).min(z.len());
    if n < 3 {
        return;
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return;
    }
    let owned_tris;
    let tris: &[[u32; 3]] = match triangles {
        Some(t) => t,
        None => {
            owned_tris = delaunay_triangulate(&lon[..n], &lat[..n]);
            &owned_tris
        }
    };
    if tris.is_empty() {
        return;
    }

    let cmap = resolve_cmap(spec, colormap);
    let (zmin, zmax) = resolve_vmin_vmax(&z[..n], None, None);
    let mut resolved: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved.sort_by(|a, b| a.total_cmp(b));
    resolved.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    if resolved.is_empty() || (filled && resolved.len() < 2) {
        let n_auto = 8usize;
        let span = if (zmax - zmin).abs() < 1e-15 {
            1.0
        } else {
            zmax - zmin
        };
        resolved = (0..=n_auto)
            .map(|i| zmin + span * (i as f64 / n_auto as f64))
            .collect();
    }

    let default_vmin = resolved.first().copied().unwrap_or(zmin);
    let default_vmax = resolved.last().copied().unwrap_or(zmax);
    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

    let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax_p - xmin_p).abs().max(1e-9);
    let jump_y = 0.45 * (ymax_p - ymin_p).abs().max(1e-9);

    if filled {
        let n_inner = resolved.len().saturating_sub(1);
        if n_inner == 0 {
            return;
        }
        let first = resolved[0];
        let last = resolved[n_inner];
        let lo_sentinel = zmin.min(first) - 1e6;
        let hi_sentinel = zmax.max(last) + 1e6;
        let mut bands: Vec<(f64, f64, [f32; 4])> = Vec::with_capacity(n_inner + 2);
        bands.push((
            lo_sentinel,
            first,
            color_to_arr(cmap.sample(0.0), eff_alpha),
        ));
        for b in 0..n_inner {
            let blo = resolved[b];
            let bhi = resolved[b + 1];
            let mid = 0.5 * (blo + bhi);
            let col = color_to_arr(cmap.sample(norm.normalize(mid, lo, hi)), eff_alpha);
            bands.push((blo, bhi, col));
        }
        bands.push((last, hi_sentinel, color_to_arr(cmap.sample(1.0), eff_alpha)));
        let last_band_idx = bands.len() - 1;

        let mut poly_buf = [(0.0_f64, 0.0_f64); 8];
        let mut proj_pts: Vec<(f64, f64)> = Vec::with_capacity(8);
        let mut mapped: Vec<(f64, f64)> = Vec::with_capacity(8);

        for &[i0, i1, i2] in tris {
            let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
            if u0 >= n || u1 >= n || u2 >= n {
                continue;
            }
            let (v0, v1, v2) = (z[u0], z[u1], z[u2]);
            let (p0, p1, p2) = ([lon[u0], lat[u0]], [lon[u1], lat[u1]], [lon[u2], lat[u2]]);
            if !v0.is_finite()
                || !v1.is_finite()
                || !v2.is_finite()
                || !p0[0].is_finite()
                || !p0[1].is_finite()
                || !p1[0].is_finite()
                || !p1[1].is_finite()
                || !p2[0].is_finite()
                || !p2[1].is_finite()
            {
                continue;
            }
            let (Some(q0), Some(q1), Some(q2)) = (
                project_lonlat_shifted(p0[0], p0[1], projection, center_lon),
                project_lonlat_shifted(p1[0], p1[1], projection, center_lon),
                project_lonlat_shifted(p2[0], p2[1], projection, center_lon),
            ) else {
                continue;
            };
            let t_min_px = q0[0].min(q1[0]).min(q2[0]);
            let t_max_px = q0[0].max(q1[0]).max(q2[0]);
            let t_min_py = q0[1].min(q1[1]).min(q2[1]);
            let t_max_py = q0[1].max(q1[1]).max(q2[1]);
            if t_max_px - t_min_px > jump_x || t_max_py - t_min_py > jump_y {
                continue;
            }

            let tri = [(p0, v0), (p1, v1), (p2, v2)];
            let tmin = v0.min(v1).min(v2);
            let tmax = v0.max(v1).max(v2);
            for (b, &(blo, bhi, band_col)) in bands.iter().enumerate() {
                if band_col[3] <= 0.0 {
                    continue;
                }
                if b == 0 {
                    if tmin >= first {
                        continue;
                    }
                } else if b == last_band_idx {
                    if tmax <= last {
                        continue;
                    }
                } else if tmax < blo || tmin > bhi {
                    continue;
                }
                let count = clip_tri_to_band_stack(&tri, blo, bhi, &mut poly_buf);
                if count < 3 {
                    continue;
                }
                proj_pts.clear();
                let mut min_px = f64::INFINITY;
                let mut max_px = f64::NEG_INFINITY;
                let mut min_py = f64::INFINITY;
                let mut max_py = f64::NEG_INFINITY;
                let mut all_ok = true;
                for &(plon, plat) in &poly_buf[..count] {
                    if let Some([px, py]) =
                        project_lonlat_shifted(plon, plat, projection, center_lon)
                    {
                        min_px = min_px.min(px);
                        max_px = max_px.max(px);
                        min_py = min_py.min(py);
                        max_py = max_py.max(py);
                        proj_pts.push((px, py));
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if !all_ok || max_px - min_px > jump_x || max_py - min_py > jump_y {
                    continue;
                }
                mapped.clear();
                for &(px, py) in &proj_pts {
                    if let Some(mp) = mapper.map_point(px, py) {
                        mapped.push(mp);
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok && mapped.len() >= 3 {
                    b2.push_convex_poly(&mapped, band_col);
                }
            }
        }
    } else {
        let mut valid_tris: Vec<[u32; 3]> = Vec::with_capacity(tris.len());
        for &[i0, i1, i2] in tris {
            let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
            if u0 >= n || u1 >= n || u2 >= n {
                continue;
            }
            if !z[u0].is_finite() || !z[u1].is_finite() || !z[u2].is_finite() {
                continue;
            }
            if let (Some(q0), Some(q1), Some(q2)) = (
                project_lonlat_shifted(lon[u0], lat[u0], projection, center_lon),
                project_lonlat_shifted(lon[u1], lat[u1], projection, center_lon),
                project_lonlat_shifted(lon[u2], lat[u2], projection, center_lon),
            ) {
                let min_px = q0[0].min(q1[0]).min(q2[0]);
                let max_px = q0[0].max(q1[0]).max(q2[0]);
                let min_py = q0[1].min(q1[1]).min(q2[1]);
                let max_py = q0[1].max(q1[1]).max(q2[1]);
                if max_px - min_px > jump_x || max_py - min_py > jump_y {
                    continue;
                }
            }
            valid_tris.push([i0, i1, i2]);
        }

        let contour_levels =
            compute_tricontours(&lon[..n], &lat[..n], &z[..n], &valid_tris, &resolved);
        let lw = if linewidth.is_finite() {
            linewidth.max(0.5)
        } else {
            0.8
        };
        let neg_dashed = colormap.starts_with("__mono_dash_");
        for cl in contour_levels {
            let col = color_to_arr(cmap.sample(norm.normalize(cl.level, lo, hi)), eff_alpha);
            if col[3] <= 0.0 {
                continue;
            }
            let ls = if neg_dashed && cl.level < 0.0 {
                LineStyle::Dashed
            } else {
                LineStyle::Solid
            };
            for poly in &cl.polylines {
                let pts: Vec<(f64, f64)> = poly.iter().map(|&[px, py]| (px, py)).collect();
                let segs = if let GeoProjection::Orthographic {
                    center_lon: ortho_lon,
                    center_lat: ortho_lat,
                } = projection
                {
                    orthographic_clip_polyline(&pts, ortho_lon, ortho_lat)
                } else {
                    project_polyline_lonlat_shifted(&pts, projection, center_lon)
                };
                for seg in segs {
                    let mapped: Vec<(f64, f64)> = seg
                        .iter()
                        .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                        .collect();
                    if mapped.len() >= 2 {
                        b2.push_polyline(&mapped, lw, ls, col);
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_geo_tricolor(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    lon: &[f64],
    lat: &[f64],
    z: &[f64],
    triangles: Option<&[[u32; 3]]>,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    norm: &ColorNorm,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    let n = lon.len().min(lat.len()).min(z.len());
    if n < 3 {
        return;
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return;
    }
    let owned_tris;
    let tris: &[[u32; 3]] = match triangles {
        Some(t) => t,
        None => {
            owned_tris = delaunay_triangulate(&lon[..n], &lat[..n]);
            &owned_tris
        }
    };
    if tris.is_empty() {
        return;
    }

    let cmap = resolve_cmap(spec, colormap);
    let (lo, hi) = resolve_vmin_vmax(&z[..n], vmin, vmax);
    let has_edges = edgecolor.is_some_and(|ec| (ec.a * eff_alpha) > 0.0)
        && edgewidth.is_finite()
        && edgewidth > 0.0;
    let ecol = edgecolor
        .map(|ec| color_to_arr(ec, eff_alpha))
        .unwrap_or([0.0; 4]);
    let mut seen_edges: HashSet<(u32, u32)> = if has_edges {
        HashSet::with_capacity(tris.len() * 2)
    } else {
        HashSet::new()
    };

    let (xmin_p, xmax_p, ymin_p, ymax_p) = projection_bounds(projection);
    let jump_x = 0.45 * (xmax_p - xmin_p).abs().max(1e-9);
    let jump_y = 0.45 * (ymax_p - ymin_p).abs().max(1e-9);

    for &[i0, i1, i2] in tris {
        let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
        if u0 >= n || u1 >= n || u2 >= n {
            continue;
        }
        let (z0, z1, z2) = (z[u0], z[u1], z[u2]);
        if !z0.is_finite() || !z1.is_finite() || !z2.is_finite() {
            continue;
        }
        let (Some(q0), Some(q1), Some(q2)) = (
            project_lonlat_shifted(lon[u0], lat[u0], projection, center_lon),
            project_lonlat_shifted(lon[u1], lat[u1], projection, center_lon),
            project_lonlat_shifted(lon[u2], lat[u2], projection, center_lon),
        ) else {
            continue;
        };
        let min_px = q0[0].min(q1[0]).min(q2[0]);
        let max_px = q0[0].max(q1[0]).max(q2[0]);
        let min_py = q0[1].min(q1[1]).min(q2[1]);
        let max_py = q0[1].max(q1[1]).max(q2[1]);
        if max_px - min_px > jump_x || max_py - min_py > jump_y {
            continue;
        }
        let (Some(s0), Some(s1), Some(s2)) = (
            mapper.map_point(q0[0], q0[1]),
            mapper.map_point(q1[0], q1[1]),
            mapper.map_point(q2[0], q2[1]),
        ) else {
            continue;
        };

        let z_mean = (z0 + z1 + z2) / 3.0;
        let col = color_to_arr(cmap.sample(norm.normalize(z_mean, lo, hi)), eff_alpha);
        if col[3] > 0.0 {
            b2.push_convex_poly(&[s0, s1, s2], col);
        }
        if has_edges && ecol[3] > 0.0 {
            for (a, b, pa, pb) in [(i0, i1, s0, s1), (i1, i2, s1, s2), (i2, i0, s2, s0)] {
                let key = if a < b { (a, b) } else { (b, a) };
                if seen_edges.insert(key) {
                    b2.push_line_segment(pa.0, pa.1, pb.0, pb.1, edgewidth, ecol);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_geo_hexbin(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    lon: &[f64],
    lat: &[f64],
    gridsize: usize,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    norm: &ColorNorm,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    let n = lon.len().min(lat.len());
    if n == 0 {
        return;
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return;
    }
    let mut proj_x = Vec::with_capacity(n);
    let mut proj_y = Vec::with_capacity(n);
    for i in 0..n {
        if let Some([px, py]) = project_lonlat_shifted(lon[i], lat[i], projection, center_lon) {
            proj_x.push(px);
            proj_y.push(py);
        }
    }
    let cells = compute_hexbin(&proj_x, &proj_y, gridsize);
    if cells.is_empty() {
        return;
    }
    let cmap = resolve_cmap(spec, colormap);
    let counts: Vec<f64> = cells.iter().map(|c| c.count as f64).collect();
    let (lo, hi) = resolve_vmin_vmax(&counts, vmin, vmax);

    for cell in &cells {
        let t = norm.normalize(cell.count as f64, lo, hi);
        let col = color_to_arr(cmap.sample(t), eff_alpha);
        if col[3] <= 0.0 {
            continue;
        }
        let mut pts = [(0.0, 0.0); 6];
        let mut ok = true;
        for (idx, &[vx, vy]) in cell.vertices.iter().enumerate() {
            if let Some(mp) = mapper.map_point(vx, vy) {
                pts[idx] = mp;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            b2.push_convex_poly(&pts, col);
        }
    }
}

fn globe_horizon_radius_pt(pb: Rect, camera: &Camera3D, radius: f64) -> Option<f64> {
    if !pb.width.is_finite()
        || !pb.height.is_finite()
        || pb.width <= 0.0
        || pb.height <= 0.0
        || !radius.is_finite()
        || radius <= 0.0
    {
        return None;
    }
    let r_ndc_y = if camera.orthographic {
        radius / 1.05
    } else {
        let d = camera.distance.max(0.1);
        if d <= radius + 1e-4 {
            return None;
        }
        let fov = camera.fov_deg.to_radians().clamp(0.1, 2.8);
        let tan_half_fov = (0.5 * fov).tan();
        let sin_alpha = radius / d;
        let cos_alpha = (1.0 - sin_alpha * sin_alpha).max(1e-12).sqrt();
        (sin_alpha / cos_alpha) / tan_half_fov
    };
    let r_pt = 0.5 * pb.height * r_ndc_y;
    if r_pt.is_finite() && r_pt > 0.0 {
        Some(r_pt)
    } else {
        None
    }
}

fn push_spherical_polyline_segment(
    b3: &mut crate::tessellate::MeshBuilder3D,
    lon0: f64,
    lat0: f64,
    lon1: f64,
    lat1: f64,
    radius: f64,
    col: [f32; 4],
    limb_cull: Option<(Vec3, f32)>,
) {
    if !lon0.is_finite() || !lat0.is_finite() || !lon1.is_finite() || !lat1.is_finite() {
        return;
    }
    let dlon = lon1 - lon0;
    if dlon.abs() > 180.0 {
        return;
    }
    let dlat = lat1 - lat0;
    let steps = (dlon.hypot(dlat) / 4.0).ceil().clamp(1.0, 64.0) as usize;
    let r32 = radius as f32;
    let mut prev_u = {
        let p = lonlat_to_sphere3d(lon0, lat0, 1.0);
        Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32)
    };
    for s in 1..=steps {
        let t = s as f64 / steps as f64;
        let lon = lon0 + dlon * t;
        let lat = lat0 + dlat * t;
        let p = lonlat_to_sphere3d(lon, lat, 1.0);
        let cur_u = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32);
        if let Some((view_dir, min_dot)) = limb_cull {
            let d0 = prev_u.dot(view_dir);
            let d1 = cur_u.dot(view_dir);
            if d0 > min_dot && d1 > min_dot {
                b3.push_line(prev_u * r32, cur_u * r32, col);
            } else if d0 > min_dot && d1 <= min_dot {
                let frac = ((d0 - min_dot) / (d0 - d1)).clamp(0.0, 1.0);
                let mid = prev_u.lerp(cur_u, frac).normalize_or_zero();
                b3.push_line(prev_u * r32, mid * r32, col);
            } else if d0 <= min_dot && d1 > min_dot {
                let frac = ((min_dot - d0) / (d1 - d0)).clamp(0.0, 1.0);
                let mid = prev_u.lerp(cur_u, frac).normalize_or_zero();
                b3.push_line(mid * r32, cur_u * r32, col);
            }
        } else {
            b3.push_line(prev_u * r32, cur_u * r32, col);
        }
        prev_u = cur_u;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_axes_globe3d(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
    camera: &Camera3D,
    show_coastlines: bool,
    show_graticules: bool,
    ocean_color: Color,
    land_color: Color,
    show_borders: bool,
    show_rivers: bool,
) -> Result<(), WgpuError> {
    const GLOBE_RADIUS: f64 = 0.74;
    const GRAT_RADIUS: f64 = 0.742;
    const COAST_RADIUS: f64 = 0.7435;
    const RIVER_RADIUS: f64 = 0.7438;
    const BORDER_RADIUS: f64 = 0.744;
    const OVERLAY_RADIUS: f64 = 0.748;

    let mut effective_camera = camera.clone();
    if !effective_camera.orthographic && (2.5..=2.7).contains(&effective_camera.distance) {
        effective_camera.distance = 2.50;
    }

    let pb = al.plot_box;
    let theme = sb.theme;
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    sb.begin_2d(Some(pb));
    sb.b2
        .push_rect(pb.x, pb.y, pb.width, pb.height, color_to_arr(bg, 1.0));
    sb.flush_2d();

    let eff_ocean = if ocean_color.a > 0.0 {
        ocean_color
    } else {
        Color::from_hex("#D8EAF6").unwrap()
    };
    let eff_land = if land_color.a > 0.0 {
        land_color
    } else {
        Color::from_hex("#EDEAE2").unwrap()
    };

    // 1. Smooth sphere mesh rendered via per-pixel land_mask R8Unorm texture shader
    let globe_start = sb.b3.idx_pos();
    let globe = build_globe_mesh(96, 192, GLOBE_RADIUS);
    let base_v = sb.b3.verts.len() as u32;
    let dummy_col = [1.0_f32; 4];
    for (&pos, &norm) in globe.vertices.iter().zip(globe.normals.iter()) {
        sb.b3.push_vert(
            Vec3::new(pos[0] as f32, pos[1] as f32, pos[2] as f32),
            Vec3::new(norm[0] as f32, norm[1] as f32, norm[2] as f32),
            dummy_col,
        );
    }
    for &[a, b, c] in &globe.indices {
        sb.b3.push_tri_idx(base_v + a, base_v + b, base_v + c);
    }
    let globe_end = sb.b3.idx_pos();

    // 2. Solid 3D overlays (Scatter lon/lat projected onto radius 0.748 with limb culling, plus 3D series)
    let view_dir = effective_camera.eye_position().normalize_or_zero();
    let scatter_min_dot: f32 = if effective_camera.orthographic {
        0.08
    } else {
        let d = effective_camera.distance.max(GLOBE_RADIUS + 0.05);
        ((GLOBE_RADIUS / d) + 0.04).max(0.08) as f32
    };
    let line_min_dot: f32 = if effective_camera.orthographic {
        0.08
    } else {
        let d = effective_camera.distance.max(GLOBE_RADIUS + 0.05);
        (GLOBE_RADIUS / d).max(0.08) as f32
    };

    let solid_start = sb.b3.idx_pos();
    let z_bounds = al.z_bounds.unwrap_or((-1.0, 1.0));
    let mapper3d = Mapper3D {
        cam: &effective_camera,
        pb_x: pb.x,
        pb_y: pb.y,
        pb_w: pb.width,
        pb_h: pb.height,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        z_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        zscale: &ax.config.zscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    };
    let color_norm = &ax.config.color_norm;
    let pb_scale = pb.width.min(pb.height).max(40.0);
    let default_area = theme.marker_size * theme.marker_size;

    for series in &ax.series {
        match series {
            SeriesSpec::Scatter {
                x,
                y,
                sizes,
                color,
                c_values,
                colormap,
                vmin,
                vmax,
                alpha,
                ..
            } => {
                let n = x.len().min(y.len());
                let cmap_ctx = if let Some(cv) = c_values.as_deref() {
                    let cmap = resolve_cmap(
                        sb.spec,
                        colormap.as_deref().unwrap_or(&theme.cmap_sequential),
                    );
                    let (lo, hi) = resolve_vmin_vmax(cv, *vmin, *vmax);
                    Some((cv, cmap, lo, hi))
                } else {
                    None
                };
                let subdivide = n <= 4000;
                for i in 0..n {
                    if !x[i].is_finite() || !y[i].is_finite() {
                        continue;
                    }
                    let u3 = lonlat_to_sphere3d(x[i], y[i], 1.0);
                    let unit_p = Vec3::new(u3[0] as f32, u3[1] as f32, u3[2] as f32);
                    if unit_p.dot(view_dir) <= scatter_min_dot {
                        continue;
                    }
                    let area = if sizes.is_empty() {
                        default_area
                    } else if sizes.len() == 1 {
                        sizes[0]
                    } else {
                        sizes.get(i).copied().unwrap_or(default_area)
                    };
                    if !area.is_finite() || area <= 0.0 {
                        continue;
                    }
                    let pt_rad = ((0.5 * area.sqrt()) / pb_scale * 1.4).clamp(0.005, 0.06) as f32;
                    let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
                        let v = cv.get(i).copied().unwrap_or(f64::NAN);
                        if !v.is_finite() {
                            continue;
                        }
                        cmap.sample(color_norm.normalize(v, lo, hi))
                    } else {
                        *color
                    };
                    let p3 = unit_p * (OVERLAY_RADIUS as f32);
                    sb.b3
                        .push_icosphere(p3, pt_rad, color_to_arr(pt_col, *alpha), subdivide);
                }
            }
            SeriesSpec::Surface3D {
                x,
                y,
                z,
                nrows,
                ncols,
                colormap,
                vmin,
                vmax,
                alpha,
                ..
            } => {
                let fast_lod = !sb.options.msaa;
                tessellate_surface_3d(
                    &mut sb.b3, sb.spec, &mapper3d, x, y, z, *nrows, *ncols, colormap, *vmin,
                    *vmax, *alpha, color_norm, fast_lod,
                )?;
            }
            SeriesSpec::Mesh3D {
                vertices,
                indices,
                vertex_colors,
                face_color,
                alpha,
                ..
            } => {
                tessellate_mesh_3d(
                    &mut sb.b3,
                    &mapper3d,
                    vertices,
                    indices,
                    vertex_colors.as_deref(),
                    *face_color,
                    *alpha,
                );
            }
            SeriesSpec::Scatter3D {
                x,
                y,
                z,
                sizes,
                color,
                c_values,
                colormap,
                vmin,
                vmax,
                alpha,
                ..
            } => {
                tessellate_scatter_3d(
                    &mut sb.b3,
                    sb.spec,
                    &mapper3d,
                    x,
                    y,
                    z,
                    sizes,
                    *color,
                    c_values.as_deref(),
                    colormap.as_deref(),
                    *vmin,
                    *vmax,
                    *alpha,
                    color_norm,
                    theme,
                )?;
            }
            _ => {}
        }
    }
    let solid_end = sb.b3.idx_pos();

    // 3. Lifted 3D graticules (20°), coastlines, borders, rivers, and Line overlays with hardware Z-testing
    let line_start = sb.b3.idx_pos();

    if show_graticules {
        let grat_col = color_to_arr(theme.grid_color, 0.22);
        // Meridians every 20 deg
        for lon_i in (-180..180).step_by(20) {
            let lon = lon_i as f64;
            let mut prev: Option<Vec3> = None;
            for lat_i in (-90..=90).step_by(3) {
                let p = lonlat_to_sphere3d(lon, lat_i as f64, GRAT_RADIUS);
                let v = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32);
                if let Some(p0) = prev {
                    sb.b3.push_line(p0, v, grat_col);
                }
                prev = Some(v);
            }
        }
        // Parallels every 20 deg
        for lat_i in (-80..=80).step_by(20) {
            let lat = lat_i as f64;
            let mut prev: Option<Vec3> = None;
            for lon_i in (-180..=180).step_by(3) {
                let p = lonlat_to_sphere3d(lon_i as f64, lat, GRAT_RADIUS);
                let v = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32);
                if let Some(p0) = prev {
                    sb.b3.push_line(p0, v, grat_col);
                }
                prev = Some(v);
            }
        }
    }

    if show_coastlines {
        let coast_col = color_to_arr(Color::from_hex("#4A5568").unwrap(), 1.0);
        for &poly in world_coastlines() {
            for edge in poly.windows(2) {
                let (lon0, lat0) = edge[0];
                let (lon1, lat1) = edge[1];
                push_spherical_polyline_segment(
                    &mut sb.b3,
                    lon0,
                    lat0,
                    lon1,
                    lat1,
                    COAST_RADIUS,
                    coast_col,
                    None,
                );
            }
        }
    }

    if show_rivers {
        let river_col = color_to_arr(Color::from_hex("#4A90D9").unwrap(), 0.9);
        for &poly in world_rivers() {
            for edge in poly.windows(2) {
                let (lon0, lat0) = edge[0];
                let (lon1, lat1) = edge[1];
                push_spherical_polyline_segment(
                    &mut sb.b3,
                    lon0,
                    lat0,
                    lon1,
                    lat1,
                    RIVER_RADIUS,
                    river_col,
                    None,
                );
            }
        }
    }

    if show_borders {
        let border_col = color_to_arr(Color::from_hex("#64748B").unwrap(), 0.85);
        for &poly in world_borders() {
            for edge in poly.windows(2) {
                let (lon0, lat0) = edge[0];
                let (lon1, lat1) = edge[1];
                push_spherical_polyline_segment(
                    &mut sb.b3,
                    lon0,
                    lat0,
                    lon1,
                    lat1,
                    BORDER_RADIUS,
                    border_col,
                    None,
                );
            }
        }
    }

    for series in &ax.series {
        if let SeriesSpec::Line {
            x, y, color, alpha, ..
        } = series
        {
            let n = x.len().min(y.len());
            let col = color_to_arr(*color, *alpha);
            for i in 1..n {
                if x[i - 1].is_finite()
                    && y[i - 1].is_finite()
                    && x[i].is_finite()
                    && y[i].is_finite()
                {
                    push_spherical_polyline_segment(
                        &mut sb.b3,
                        x[i - 1],
                        y[i - 1],
                        x[i],
                        y[i],
                        OVERLAY_RADIUS,
                        col,
                        Some((view_dir, line_min_dot)),
                    );
                }
            }
        }
    }
    let line_end = sb.b3.idx_pos();

    sb.items.push(SceneItem::BatchGlobe(DrawBatchGlobe {
        axes_id: ax.id,
        plot_box: pb,
        camera: effective_camera.clone(),
        ocean_color: color_to_arr(eff_ocean, eff_ocean.a),
        land_color: color_to_arr(eff_land, eff_land.a),
        globe_range: globe_start..globe_end,
        solid_range: solid_start..solid_end,
        line_range: line_start..line_end,
    }));

    // 4. Crisp circular 2D horizon border ring matching the projected sphere silhouette pixel-for-pixel
    if let Some(horizon_r_pt) = globe_horizon_radius_pt(pb, &effective_camera, GLOBE_RADIUS) {
        sb.begin_2d(Some(pb));
        let border_col = color_to_arr(Color::from_hex("#22252A").unwrap(), 1.0);
        push_circle_outline(
            &mut sb.b2,
            pb.center_x(),
            pb.center_y(),
            horizon_r_pt,
            192,
            0.85,
            border_col,
        );
        sb.flush_2d();
    }

    Ok(())
}
