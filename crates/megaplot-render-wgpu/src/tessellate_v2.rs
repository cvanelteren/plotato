//! v0.2.0 GPU tessellation extensions: Polar, Geo, Globe3D, Twin axes, Patches,
//! Ear-clipping triangulation, HexBin, Stem, Pie, and StreamPlot.

use std::f64::consts::TAU;

use glam::Vec3;
use megaplot_core::{
    AxesSpec, Camera3D, ColorNorm, GeoProjection, PatchSpec, SeriesSpec, compute_contours,
    compute_hexbin, compute_streamlines,
};
use megaplot_geo::{
    build_globe_mesh, graticule_lines, lonlat_to_sphere3d, project_lonlat,
    project_polyline_lonlat, projection_boundary, world_coastlines,
};
use megaplot_layout::{AxesLayout, Rect, TwinAxisLayout};
use megaplot_style::{
    Color, Colormap, FontWeight, LineStyle, MarkerShape, TextAlign, Theme, TickDirection,
};

use crate::WgpuError;
use crate::context::{MarkerInstance, marker_shape_id};
use crate::scene::{DrawBatchGlobe, SceneItem};
use crate::tessellate::{
    DataMapper2D, Mapper3D, MeshBuilder2D, SceneBuilder, color_to_arr, push_positioned_label,
    resolve_vmin_vmax, series_zorder, tessellate_mesh_3d, tessellate_scatter_3d,
    tessellate_surface_3d, tick_endpoints,
};
use crate::text::TextLabel;

/// Ear-clipping polygon triangulation supporting arbitrary simple concave polygons.
pub(crate) fn push_polygon_ear_clip(
    b2: &mut MeshBuilder2D,
    pts: &[(f64, f64)],
    col: [f32; 4],
) {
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
    if col[3] <= 0.0
        || !sx.is_finite()
        || !sy.is_finite()
        || !tx.is_finite()
        || !ty.is_finite()
    {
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
        head_length.max(1.5).min(len * 0.7)
    } else {
        4.5_f64.min(len * 0.7)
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
        b2.push_line_segment(sx, sy, ex, ey, lw, col);
    }
    let head = [(tx, ty), (ex + px * hw, ey + py * hw), (ex - px * hw, ey - py * hw)];
    b2.push_convex_poly(&head, col);
}

pub(crate) fn tessellate_patches_2d(
    sb: &mut SceneBuilder<'_>,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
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
                    sb.b2.push_rect(rx, ry, rw, rh, color_to_arr(*color, *alpha));
                    if let Some(ec) = edgecolor {
                        sb.b2.push_rect_outline(
                            rx,
                            ry,
                            rw,
                            rh,
                            theme.patch_linewidth,
                            color_to_arr(*ec, *alpha),
                        );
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
                    sb.b2.push_rect(rx, ry, rw, rh, color_to_arr(*color, *alpha));
                    if let Some(ec) = edgecolor {
                        sb.b2.push_rect_outline(
                            rx,
                            ry,
                            rw,
                            rh,
                            theme.patch_linewidth,
                            color_to_arr(*ec, *alpha),
                        );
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
            } => {
                if let (Some((x0, y0)), Some((x1, y1))) = (
                    mapper.map_point(*x, *y),
                    mapper.map_point(*x + *width, *y + *height),
                ) {
                    let rx = x0.min(x1);
                    let ry = y0.min(y1);
                    let rw = (x1 - x0).abs();
                    let rh = (y1 - y0).abs();
                    sb.b2.push_rect(rx, ry, rw, rh, color_to_arr(*facecolor, *alpha));
                    if let Some(ec) = edgecolor
                        && *edgewidth > 0.0
                    {
                        sb.b2
                            .push_rect_outline(rx, ry, rw, rh, *edgewidth, color_to_arr(*ec, *alpha));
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
            } => {
                if let (Some((tx, ty)), Some((sx, sy))) =
                    (mapper.map_point(*x, *y), mapper.map_point(xytext[0], xytext[1]))
                {
                    push_arrow_2d(
                        &mut sb.b2,
                        sx,
                        sy,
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
    let spines = tx.config.spines;
    let draw_right_spine = spines.map(|s| s.right).unwrap_or(true);
    let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
    let edge_lw = theme.axes_linewidth;
    let hw = 0.5 * edge_lw;
    if draw_right_spine && edge_lw > 0.0 && edge_col[3] > 0.0 {
        sb.b2.push_line_segment(
            pb.right(),
            pb.y - hw,
            pb.right(),
            pb.bottom() + hw,
            edge_lw,
            edge_col,
        );
    }

    let tick_out = match theme.tick_direction {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };
    let tick_col = color_to_arr(theme.tick_color, 1.0);

    for t in &tl.ticks.major {
        let py = twin_mapper.map_y(t.value);
        if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
            continue;
        }
        let (x1, x2) = tick_endpoints(pb.right(), theme.tick_major_size, theme.tick_direction, true);
        sb.b2
            .push_line_segment(x1, py, x2, py, theme.tick_major_width, tick_col);

        if !t.label.is_empty() {
            sb.labels.push(TextLabel {
                text: t.label.clone(),
                x_pt: pb.right() + tick_out + theme.tick_major_pad,
                y_pt: py,
                font_size_pt: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: theme.tick_color,
                align: TextAlign::Left,
                rotation_deg: 0.0,
            });
        }
    }

    if tx.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible) {
        for &mv in &tl.ticks.minor {
            let py = twin_mapper.map_y(mv);
            if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                continue;
            }
            let (x1, x2) =
                tick_endpoints(pb.right(), theme.tick_minor_size, theme.tick_direction, true);
            sb.b2
                .push_line_segment(x1, py, x2, py, theme.tick_minor_width, tick_col);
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
    let spines = ty.config.spines;
    let draw_top_spine = spines.map(|s| s.top).unwrap_or(true);
    let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
    let edge_lw = theme.axes_linewidth;
    let hw = 0.5 * edge_lw;
    if draw_top_spine && edge_lw > 0.0 && edge_col[3] > 0.0 {
        sb.b2
            .push_line_segment(pb.x - hw, pb.y, pb.right() + hw, pb.y, edge_lw, edge_col);
    }

    let tick_out = match theme.tick_direction {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };
    let tick_col = color_to_arr(theme.tick_color, 1.0);

    for t in &tl.ticks.major {
        let px = twin_mapper.map_x(t.value);
        if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
            continue;
        }
        let (y1, y2) = tick_endpoints(pb.y, theme.tick_major_size, theme.tick_direction, false);
        sb.b2
            .push_line_segment(px, y1, px, y2, theme.tick_major_width, tick_col);

        if !t.label.is_empty() {
            let (_, th) =
                megaplot_style::estimate_text_size(&t.label, theme.tick_label_size, false);
            sb.labels.push(TextLabel {
                text: t.label.clone(),
                x_pt: px,
                y_pt: pb.y - tick_out - theme.tick_major_pad - 0.5 * th,
                font_size_pt: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: theme.tick_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
            });
        }
    }

    if ty.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible) {
        for &mv in &tl.ticks.minor {
            let px = twin_mapper.map_x(mv);
            if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                continue;
            }
            let (y1, y2) =
                tick_endpoints(pb.y, theme.tick_minor_size, theme.tick_direction, false);
            sb.b2
                .push_line_segment(px, y1, px, y2, theme.tick_minor_width, tick_col);
        }
    }

    if let Some(lbl) = &tl.label {
        push_positioned_label(&mut sb.labels, lbl);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_hexbin(
    b2: &mut MeshBuilder2D,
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
    let cmap = Colormap::by_name(colormap)?;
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
            if let (Some((bx, by)), Some((px, py))) =
                (mapper.map_point(x[i], baseline), mapper.map_point(x[i], y[i]))
            {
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
            });
        }

        angle += sweep;
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_streamplot(
    b2: &mut MeshBuilder2D,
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
        (None, Some(name)) => Some(Colormap::by_name(name)?),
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
        (arrow_size * 0.72).clamp(3.0, 6.5)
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
    pub r_min: f64,
    pub r_span: f64,
}

impl PolarMapper {
    pub(crate) fn new(plot_box: Rect, y_bounds: (f64, f64)) -> Self {
        let cx = plot_box.center_x();
        let cy = plot_box.center_y();
        let outer_r = 0.5 * plot_box.width.min(plot_box.height) * 0.80;
        let r_min = y_bounds.0;
        let r_span = (y_bounds.1 - y_bounds.0).max(1e-12);
        Self {
            cx,
            cy,
            outer_r,
            r_min,
            r_span,
        }
    }

    #[inline]
    pub(crate) fn map_polar(&self, theta_rad: f64, r: f64) -> Option<(f64, f64)> {
        if !theta_rad.is_finite() || !r.is_finite() || self.outer_r <= 0.0 {
            return None;
        }
        let rad_pt = ((r - self.r_min) / self.r_span) * self.outer_r;
        if !rad_pt.is_finite() {
            return None;
        }
        let (sin_t, cos_t) = theta_rad.sin_cos();
        Some((self.cx + rad_pt * cos_t, self.cy - rad_pt * sin_t))
    }
}

pub(crate) fn tessellate_axes_polar(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let theme = sb.theme;
    let pm = PolarMapper::new(pb, al.y_bounds);

    sb.begin_2d(Some(pb));
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    sb.b2
        .push_rect(pb.x, pb.y, pb.width, pb.height, color_to_arr(bg, 1.0));
    push_circle_fill(&mut sb.b2, pm.cx, pm.cy, pm.outer_r, 72, color_to_arr(bg, 1.0));

    // Circular grid rings + radial spokes every 45 degrees
    let show_grid = ax.config.grid_x.unwrap_or(true) || ax.config.grid_y.unwrap_or(true);
    let grid_col = color_to_arr(theme.grid_color, theme.grid_alpha.max(0.15));
    let grid_lw = theme.grid_linewidth.max(0.5);
    if show_grid {
        let mut rings: Vec<f64> = al
            .y_ticks
            .major
            .iter()
            .filter_map(|t| {
                if t.value > pm.r_min + 1e-12 && t.value <= al.y_bounds.1 + 1e-9 {
                    Some(t.value)
                } else {
                    None
                }
            })
            .collect();
        if rings.is_empty() {
            for k in 1..=4 {
                rings.push(pm.r_min + pm.r_span * (k as f64 / 4.0));
            }
        }
        for &rv in &rings {
            let rr = ((rv - pm.r_min) / pm.r_span) * pm.outer_r;
            if rr > 0.5 && rr <= pm.outer_r + 0.5 {
                push_circle_outline(&mut sb.b2, pm.cx, pm.cy, rr, 64, grid_lw, grid_col);
            }
        }
        for k in 0..8 {
            let ang = (k as f64 * 45.0).to_radians();
            let (sa, ca) = ang.sin_cos();
            sb.b2.push_line_segment(
                pm.cx,
                pm.cy,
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
                alpha,
                ..
            } => {
                let n = x.len().min(y.len());
                let lcol = color_to_arr(*color, *alpha);
                if *linestyle != LineStyle::None && *linewidth > 0.0 && lcol[3] > 0.0 {
                    let mut run = Vec::with_capacity(n);
                    for i in 0..n {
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
                    if sb.options.instanced_markers
                        && let Some(shape_id) = marker_shape_id(*marker)
                    {
                        let inst_start = sb.marker_instances.len() as u32;
                        let fill = color_to_arr(*color, *alpha);
                        let rad = (0.5 * *markersize) as f32;
                        for i in 0..n {
                            if let Some((px, py)) = pm.map_polar(x[i], y[i]) {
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
                            if let Some((px, py)) = pm.map_polar(x[i], y[i]) {
                                sb.b2.push_marker(
                                    *marker,
                                    px,
                                    py,
                                    *markersize,
                                    *color,
                                    None,
                                    0.0,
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
                    let cmap =
                        Colormap::by_name(colormap.as_deref().unwrap_or(&theme.cmap_sequential))?;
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
                    let ec_arr = edgecolor
                        .filter(|_| edgewidth.is_finite() && *edgewidth > 0.0)
                        .map(|ec| color_to_arr(ec, *alpha))
                        .unwrap_or([0.0; 4]);
                    let ew = if ec_arr[3] > 0.0 {
                        *edgewidth as f32
                    } else {
                        0.0
                    };
                    for i in 0..n {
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
                        sb.marker_instances.push(MarkerInstance {
                            cx: px as f32,
                            cy: py as f32,
                            radius: (0.5 * area.sqrt()) as f32,
                            shape_id,
                            fill_color: color_to_arr(pt_col, *alpha),
                            edge_color: ec_arr,
                            edge_width: ew,
                        });
                    }
                    let inst_end = sb.marker_instances.len() as u32;
                    sb.push_marker_instances(Some(pb), inst_start, inst_end);
                } else {
                    for i in 0..n {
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
                    let b = bottoms.as_deref().and_then(|bs| bs.get(i).copied()).unwrap_or(0.0);
                    if !th.is_finite() || !h.is_finite() || !b.is_finite() {
                        continue;
                    }
                    let r0 = ((b - pm.r_min) / pm.r_span) * pm.outer_r;
                    let r1 = (((b + h) - pm.r_min) / pm.r_span) * pm.outer_r;
                    let r_in = r0.min(r1).max(0.0);
                    let r_out = r0.max(r1).max(0.0);
                    if r_out <= r_in {
                        continue;
                    }
                    let segs = ((2.0 * half_w / 0.08).ceil() as usize).clamp(4, 32);
                    let mut outer_pts = Vec::with_capacity(segs + 1);
                    let mut inner_pts = Vec::with_capacity(segs + 1);
                    for s in 0..=segs {
                        let a = (th - half_w) + (2.0 * half_w) * (s as f64 / segs as f64);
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
                            sb.b2
                                .push_quad(p1_run[i], p1_run[i + 1], p2_run[i + 1], p2_run[i], fill_col);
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
            _ => {}
        }
    }
    sb.flush_2d();

    // Unclipped outer circular spine & degree labels
    sb.begin_2d(None);
    let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
    push_circle_outline(
        &mut sb.b2,
        pm.cx,
        pm.cy,
        pm.outer_r,
        72,
        theme.axes_linewidth,
        edge_col,
    );

    let lbl_r = pm.outer_r + theme.tick_major_pad + 3.5;
    for k in 0..8 {
        let deg = k * 45;
        let ang = (deg as f64).to_radians();
        let (sa, ca) = ang.sin_cos();
        let align = if ca > 0.3 {
            TextAlign::Left
        } else if ca < -0.3 {
            TextAlign::Right
        } else {
            TextAlign::Center
        };
        sb.labels.push(TextLabel {
            text: format!("{deg}°"),
            x_pt: pm.cx + lbl_r * ca,
            y_pt: pm.cy - lbl_r * sa,
            font_size_pt: theme.tick_label_size,
            weight: FontWeight::Normal,
            color: theme.tick_color,
            align,
            rotation_deg: 0.0,
        });
    }

    // Subtle radial labels along 22.5 degrees
    let r_label_ang = 22.5_f64.to_radians();
    let (rsa, rca) = r_label_ang.sin_cos();
    for t in &al.y_ticks.major {
        if t.value > pm.r_min + 1e-12 && t.value < al.y_bounds.1 - 1e-9 && !t.label.is_empty() {
            let rr = ((t.value - pm.r_min) / pm.r_span) * pm.outer_r;
            if rr > 4.0 && rr < pm.outer_r - 2.0 {
                sb.labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: pm.cx + rr * rca,
                    y_pt: pm.cy - rr * rsa,
                    font_size_pt: (theme.tick_label_size * 0.9).max(6.5),
                    weight: FontWeight::Normal,
                    color: theme.tick_color,
                    align: TextAlign::Center,
                    rotation_deg: 0.0,
                });
            }
        }
    }
    sb.flush_2d();

    Ok(())
}

/// Clip a `(lon_deg, lat_deg)` closed polygon onto the front hemisphere of an orthographic view
/// using Sutherland-Hodgman on the unit sphere so continents never fail to fill near the horizon.
fn clip_coastline_orthographic(
    poly: &[(f64, f64)],
    center_lon: f64,
    center_lat: f64,
) -> Vec<[f64; 2]> {
    let center = Vec3::from_array(
        lonlat_to_sphere3d(center_lon, center_lat, 1.0).map(|v| v as f32),
    )
    .normalize_or_zero();

    let mut ring: Vec<Vec3> = poly
        .iter()
        .map(|&(lon, lat)| Vec3::from_array(lonlat_to_sphere3d(lon, lat, 1.0).map(|v| v as f32)))
        .collect();
    if ring.len() >= 2 && ring.first() == ring.last() {
        ring.pop();
    }
    if ring.len() < 3 {
        return Vec::new();
    }

    let mut clipped: Vec<Vec3> = Vec::with_capacity(ring.len() + 4);
    let mut prev = *ring.last().unwrap();
    let mut prev_d = prev.dot(center);
    for curr in ring {
        let curr_d = curr.dot(center);
        if curr_d >= 0.0 {
            if prev_d < 0.0 {
                let t = (-prev_d / (curr_d - prev_d)).clamp(0.0, 1.0);
                clipped.push((prev + (curr - prev) * t).normalize_or_zero());
            }
            clipped.push(curr);
        } else if prev_d >= 0.0 {
            let t = (-prev_d / (curr_d - prev_d)).clamp(0.0, 1.0);
            clipped.push((prev + (curr - prev) * t).normalize_or_zero());
        }
        prev = curr;
        prev_d = curr_d;
    }

    if clipped.len() < 3 {
        return Vec::new();
    }

    // Project unit sphere points onto the orthographic tangent plane matching `project_lonlat`.
    let lon0 = center_lon.to_radians();
    let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
    let east = Vec3::new(-lon0.sin() as f32, lon0.cos() as f32, 0.0).normalize_or_zero();
    let north = Vec3::new(
        -(lat0.sin() * lon0.cos()) as f32,
        -(lat0.sin() * lon0.sin()) as f32,
        lat0.cos() as f32,
    )
    .normalize_or_zero();

    clipped
        .into_iter()
        .map(|p| [p.dot(east) as f64, p.dot(north) as f64])
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_axes_geo(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
    projection: GeoProjection,
    show_coastlines: bool,
    show_graticules: bool,
    ocean_color: Option<Color>,
    land_color: Option<Color>,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let theme = sb.theme;
    let mapper = DataMapper2D {
        plot_box: pb,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &megaplot_core::ScaleKind::Linear,
        yscale: &megaplot_core::ScaleKind::Linear,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    };

    sb.begin_2d(Some(pb));
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    sb.b2
        .push_rect(pb.x, pb.y, pb.width, pb.height, color_to_arr(bg, 1.0));

    let bg_lum = 0.2126 * bg.r + 0.7152 * bg.g + 0.0722 * bg.b;
    let eff_ocean = ocean_color.unwrap_or_else(|| {
        if bg_lum < 0.35 {
            bg.lerp(Color::from_hex("#2b5b84").unwrap(), 0.35)
        } else {
            Color::from_hex("#e4eff7").unwrap()
        }
    });
    let eff_land = land_color.unwrap_or_else(|| {
        if bg_lum < 0.35 {
            bg.lerp(Color::from_hex("#6a737d").unwrap(), 0.35)
        } else {
            Color::from_hex("#e6e2d8").unwrap()
        }
    });

    // 1. Fill projection boundary with ocean color
    let boundary_map = projection_boundary(projection);
    let mut boundary_px = Vec::with_capacity(boundary_map.len());
    for &[mx, my] in &boundary_map {
        if let Some(p) = mapper.map_point(mx, my) {
            boundary_px.push(p);
        }
    }
    if boundary_px.len() >= 3 {
        push_polygon_ear_clip(&mut sb.b2, &boundary_px, color_to_arr(eff_ocean, 1.0));
    }

    // 2. Graticule lines
    if show_graticules {
        let grat_col = color_to_arr(theme.grid_color, theme.grid_alpha.max(0.18));
        let grat_lw = theme.grid_linewidth.min(0.6).max(0.4);
        for seg in graticule_lines(projection, 30.0, 30.0) {
            let pts: Vec<(f64, f64)> = seg
                .iter()
                .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                .collect();
            if pts.len() >= 2 {
                sb.b2.push_solid_polyline(&pts, grat_lw, grat_col);
            }
        }
    }

    // 3. World coastlines fill + stroke
    if show_coastlines {
        let land_col = color_to_arr(eff_land, 1.0);
        let coast_stroke = color_to_arr(theme.axes_edgecolor, 0.7);
        for &poly in world_coastlines() {
            match projection {
                GeoProjection::Orthographic {
                    center_lon,
                    center_lat,
                } => {
                    let clipped_map = clip_coastline_orthographic(poly, center_lon, center_lat);
                    let pts: Vec<(f64, f64)> = clipped_map
                        .iter()
                        .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                        .collect();
                    if pts.len() >= 3 {
                        push_polygon_ear_clip(&mut sb.b2, &pts, land_col);
                    }
                }
                _ => {
                    let mut pts = Vec::with_capacity(poly.len());
                    for &(lon, lat) in poly {
                        if let Some([mx, my]) = project_lonlat(lon, lat, projection)
                            && let Some(p) = mapper.map_point(mx, my)
                        {
                            pts.push(p);
                        }
                    }
                    if pts.len() >= 3 {
                        push_polygon_ear_clip(&mut sb.b2, &pts, land_col);
                    }
                }
            }

            for seg in project_polyline_lonlat(poly, projection) {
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

    // 4. Projected data series (Line, Scatter, Contour, Quiver) sorted by zorder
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
                alpha,
                ..
            } => {
                let n = x.len().min(y.len());
                let lonlat_pts: Vec<(f64, f64)> = (0..n).map(|i| (x[i], y[i])).collect();
                let lcol = color_to_arr(*color, *alpha);
                if *linestyle != LineStyle::None && *linewidth > 0.0 && lcol[3] > 0.0 {
                    for seg in project_polyline_lonlat(&lonlat_pts, projection) {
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
                    for &(lon, lat) in &lonlat_pts {
                        if let Some([mx, my]) = project_lonlat(lon, lat, projection)
                            && let Some((px, py)) = mapper.map_point(mx, my)
                        {
                            sb.b2.push_marker(
                                *marker,
                                px,
                                py,
                                *markersize,
                                *color,
                                None,
                                0.0,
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
                    let cmap =
                        Colormap::by_name(colormap.as_deref().unwrap_or(&theme.cmap_sequential))?;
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
                    let ec_arr = edgecolor
                        .filter(|_| edgewidth.is_finite() && *edgewidth > 0.0)
                        .map(|ec| color_to_arr(ec, *alpha))
                        .unwrap_or([0.0; 4]);
                    let ew = if ec_arr[3] > 0.0 {
                        *edgewidth as f32
                    } else {
                        0.0
                    };
                    for i in 0..n {
                        let Some([mx, my]) = project_lonlat(x[i], y[i], projection) else {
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
                        sb.marker_instances.push(MarkerInstance {
                            cx: px as f32,
                            cy: py as f32,
                            radius: (0.5 * area.sqrt()) as f32,
                            shape_id,
                            fill_color: color_to_arr(pt_col, *alpha),
                            edge_color: ec_arr,
                            edge_width: ew,
                        });
                    }
                    let inst_end = sb.marker_instances.len() as u32;
                    sb.push_marker_instances(Some(pb), inst_start, inst_end);
                } else {
                    for i in 0..n {
                        let Some([mx, my]) = project_lonlat(x[i], y[i], projection) else {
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
                colormap,
                vmin,
                vmax,
                linewidth,
                alpha,
                ..
            } => {
                if *nrows >= 2 && *ncols >= 2 && nrows * ncols == z.len() {
                    let cmap = Colormap::by_name(colormap)?;
                    let (zmin, zmax) = resolve_vmin_vmax(z, None, None);
                    let mut resolved: Vec<f64> =
                        levels.iter().copied().filter(|v| v.is_finite()).collect();
                    resolved.sort_by(|a, b| a.total_cmp(b));
                    resolved.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
                    if resolved.is_empty() {
                        let span = if (zmax - zmin).abs() < 1e-15 { 1.0 } else { zmax - zmin };
                        resolved = (0..=8).map(|i| zmin + span * (i as f64 / 8.0)).collect();
                    }
                    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(zmin);
                    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(zmax);
                    let contours = compute_contours(x, y, z, *nrows, *ncols, &resolved);
                    let lw = linewidth.max(0.5);
                    let _ = filled;
                    for cl in contours {
                        let col = color_to_arr(cmap.sample(norm.normalize(cl.level, lo, hi)), *alpha);
                        for poly in &cl.polylines {
                            let ll: Vec<(f64, f64)> = poly.iter().map(|&[a, b]| (a, b)).collect();
                            for seg in project_polyline_lonlat(&ll, projection) {
                                let pts: Vec<(f64, f64)> = seg
                                    .iter()
                                    .filter_map(|&[mx, my]| mapper.map_point(mx, my))
                                    .collect();
                                if pts.len() >= 2 {
                                    sb.b2.push_solid_polyline(&pts, lw, col);
                                }
                            }
                        }
                    }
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
                    let target_max_pt =
                        (pb.width.min(pb.height) / ((n as f64).sqrt().max(2.0) * 1.4))
                            .clamp(10.0, 26.0);
                    for i in 0..n {
                        if !u[i].is_finite() || !v[i].is_finite() {
                            continue;
                        }
                        let mag = u[i].hypot(v[i]);
                        if mag <= 1e-12 {
                            continue;
                        }
                        let Some([mx0, my0]) = project_lonlat(x[i], y[i], projection) else {
                            continue;
                        };
                        let Some((px, py)) = mapper.map_point(mx0, my0) else {
                            continue;
                        };
                        let step = scale.unwrap_or(0.5 / mag);
                        let lon1 = x[i] + u[i] * step;
                        let lat1 = (y[i] + v[i] * step).clamp(-89.9, 89.9);
                        let Some([mx1, my1]) = project_lonlat(lon1, lat1, projection) else {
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
            _ => {}
        }
    }

    // 5. Stroke projection boundary crisp on top
    if boundary_px.len() >= 2 {
        sb.b2.push_solid_polyline(
            &boundary_px,
            theme.axes_linewidth,
            color_to_arr(theme.axes_edgecolor, 1.0),
        );
    }
    sb.flush_2d();

    Ok(())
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
        let f = 1.0 / (0.5 * fov).tan();
        f * (radius / (d * d - radius * radius).sqrt())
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
    let mut prev = {
        let p = lonlat_to_sphere3d(lon0, lat0, radius);
        Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32)
    };
    for s in 1..=steps {
        let t = s as f64 / steps as f64;
        let lon = lon0 + dlon * t;
        let lat = lat0 + dlat * t;
        let p = lonlat_to_sphere3d(lon, lat, radius);
        let cur = Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32);
        b3.push_line(prev, cur, col);
        prev = cur;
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
) -> Result<(), WgpuError> {
    const GLOBE_RADIUS: f64 = 0.54;
    const GRAT_RADIUS: f64 = 0.5415;
    const COAST_RADIUS: f64 = 0.5425;
    const OVERLAY_RADIUS: f64 = 0.546;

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
    let globe = build_globe_mesh(64, 128, GLOBE_RADIUS);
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

    // 2. Solid 3D overlays (Scatter lon/lat projected onto radius 0.546, plus 3D series)
    let solid_start = sb.b3.idx_pos();
    let z_bounds = al.z_bounds.unwrap_or((-1.0, 1.0));
    let mapper3d = Mapper3D {
        cam: camera,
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
                    let cmap =
                        Colormap::by_name(colormap.as_deref().unwrap_or(&theme.cmap_sequential))?;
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
                    let p3 = lonlat_to_sphere3d(x[i], y[i], OVERLAY_RADIUS);
                    sb.b3.push_icosphere(
                        Vec3::new(p3[0] as f32, p3[1] as f32, p3[2] as f32),
                        pt_rad,
                        color_to_arr(pt_col, *alpha),
                        subdivide,
                    );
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
                tessellate_surface_3d(
                    &mut sb.b3,
                    &mapper3d,
                    x,
                    y,
                    z,
                    *nrows,
                    *ncols,
                    colormap,
                    *vmin,
                    *vmax,
                    *alpha,
                    color_norm,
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

    // 3. Lifted 3D graticules, dark-slate coastlines, and Line (lon, lat) overlays with hardware Z-testing
    let line_start = sb.b3.idx_pos();

    if show_graticules {
        let grat_col = color_to_arr(theme.grid_color, 0.22);
        // Meridians every 30 deg
        for lon_i in (-180..180).step_by(30) {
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
        // Parallels every 30 deg
        for lat_i in (-60..=60).step_by(30) {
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
                if x[i - 1].is_finite() && y[i - 1].is_finite() && x[i].is_finite() && y[i].is_finite() {
                    push_spherical_polyline_segment(
                        &mut sb.b3,
                        x[i - 1],
                        y[i - 1],
                        x[i],
                        y[i],
                        OVERLAY_RADIUS,
                        col,
                    );
                }
            }
        }
    }
    let line_end = sb.b3.idx_pos();

    sb.items.push(SceneItem::BatchGlobe(DrawBatchGlobe {
        plot_box: pb,
        camera: camera.clone(),
        ocean_color: color_to_arr(eff_ocean, eff_ocean.a),
        land_color: color_to_arr(eff_land, eff_land.a),
        globe_range: globe_start..globe_end,
        solid_range: solid_start..solid_end,
        line_range: line_start..line_end,
    }));

    // 4. Crisp circular 2D horizon border ring around the projected sphere silhouette
    if let Some(horizon_r_pt) = globe_horizon_radius_pt(pb, camera, GLOBE_RADIUS) {
        sb.begin_2d(Some(pb));
        let border_col = color_to_arr(Color::from_hex("#22252A").unwrap(), 1.0);
        push_circle_outline(
            &mut sb.b2,
            pb.center_x(),
            pb.center_y(),
            horizon_r_pt,
            144,
            0.85,
            border_col,
        );
        sb.flush_2d();
    }

    Ok(())
}
