//! v0.3.0 GPU tessellation extensions: HatchPattern clipping, Barbs, TriColor,
//! TriContour, SecondaryAxisLayout, and exact Orthographic horizon-arc clipping.

use std::collections::HashSet;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use plotato_core::{
    AxesProjection, AxesSpec, ColorNorm, FigureSpec, ScaleKind, SeriesSpec, Side, compute_ticks,
    compute_tricontour_filled_bands, compute_tricontours, delaunay_triangulate,
};
use plotato_geo::lonlat_to_sphere3d;
use plotato_layout::{AxesLayout, Rect};
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, Theme, TickDirection,
    estimate_text_size,
};

use crate::WgpuError;
use crate::context::{MarkerInstance, marker_shape_id};
use crate::tessellate::{
    DataMapper2D, MeshBuilder2D, SceneBuilder, color_to_arr, push_positioned_label, resolve_cmap,
    resolve_vmin_vmax, series_zorder,
};
use crate::tessellate_v2::{
    push_circle_fill, tessellate_patches_2d, tessellate_reference_patches_2d,
    tessellate_shape_patches_2d,
};
use crate::text::TextLabel;

const HATCH_STEP_PT: f64 = 4.5;
const HATCH_LW_PT: f64 = 0.6;
const HATCH_DOT_R_PT: f64 = 0.72;

#[inline]
pub(crate) fn effective_hatch(local: HatchPattern, fallback: HatchPattern) -> HatchPattern {
    if !local.is_none() { local } else { fallback }
}

#[inline]
pub(crate) fn resolve_hatch_color(
    fill: Color,
    edgecolor: Option<Color>,
    theme: &Theme,
    alpha: f32,
) -> [f32; 4] {
    let c = edgecolor.unwrap_or_else(|| {
        let lum = 0.2126 * fill.r + 0.7152 * fill.g + 0.0722 * fill.b;
        if fill.a > 0.2 && lum < 0.18 {
            Color::WHITE
        } else {
            theme.axes_edgecolor
        }
    });
    color_to_arr(c, alpha)
}

/// Clip a line `nx * x + ny * y = c` against `[x0, x1] x [y0, y1]` and draw if visible.
#[allow(clippy::too_many_arguments)]
fn push_clipped_rect_line(
    b2: &mut MeshBuilder2D,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    nx: f64,
    ny: f64,
    c: f64,
    lw: f64,
    col: [f32; 4],
) {
    // Line equation: nx * x + ny * y = c, direction d = (-ny, nx)
    // Choose a base point P0 on the line: P0 = (nx * c, ny * c)
    let p0x = nx * c;
    let p0y = ny * c;
    let dx = -ny;
    let dy = nx;

    let mut t_min = f64::NEG_INFINITY;
    let mut t_max = f64::INFINITY;

    let clip_axis =
        |p: f64, d: f64, min_v: f64, max_v: f64, t_min: &mut f64, t_max: &mut f64| -> bool {
            if d.abs() < 1e-12 {
                return p >= min_v && p <= max_v;
            }
            let t0 = (min_v - p) / d;
            let t1 = (max_v - p) / d;
            let (lo, hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
            *t_min = t_min.max(lo);
            *t_max = t_max.min(hi);
            *t_min <= *t_max
        };

    if !clip_axis(p0x, dx, x0, x1, &mut t_min, &mut t_max) {
        return;
    }
    if !clip_axis(p0y, dy, y0, y1, &mut t_min, &mut t_max) {
        return;
    }
    if !t_min.is_finite() || !t_max.is_finite() || t_max - t_min < 0.4 {
        return;
    }
    let ax = p0x + t_min * dx;
    let ay = p0y + t_min * dy;
    let bx = p0x + t_max * dx;
    let by = p0y + t_max * dy;
    b2.push_line_segment(ax, ay, bx, by, lw, col);
}

/// Tessellate a [`HatchPattern`] clipped strictly inside rectangle `(rx, ry, rw, rh)`.
pub(crate) fn push_hatch_rect(
    b2: &mut MeshBuilder2D,
    rx: f64,
    ry: f64,
    rw: f64,
    rh: f64,
    hatch: HatchPattern,
    col: [f32; 4],
) {
    if hatch.is_none()
        || col[3] <= 0.0
        || !rx.is_finite()
        || !ry.is_finite()
        || !rw.is_finite()
        || !rh.is_finite()
        || rw <= 0.8
        || rh <= 0.8
    {
        return;
    }

    let pad = (0.5 * HATCH_LW_PT).min(0.2 * rw.min(rh));
    let x0 = rx + pad;
    let x1 = rx + rw - pad;
    let y0 = ry + pad;
    let y1 = ry + rh - pad;
    if x1 <= x0 || y1 <= y0 {
        return;
    }

    let emit_horizontal = |b2: &mut MeshBuilder2D| {
        let k0 = (y0 / HATCH_STEP_PT).ceil() as i64;
        let k1 = (y1 / HATCH_STEP_PT).floor() as i64;
        for k in k0..=k1 {
            let y = k as f64 * HATCH_STEP_PT;
            if y >= y0 && y <= y1 {
                b2.push_line_segment(x0, y, x1, y, HATCH_LW_PT, col);
            }
        }
    };

    let emit_vertical = |b2: &mut MeshBuilder2D| {
        let k0 = (x0 / HATCH_STEP_PT).ceil() as i64;
        let k1 = (x1 / HATCH_STEP_PT).floor() as i64;
        for k in k0..=k1 {
            let x = k as f64 * HATCH_STEP_PT;
            if x >= x0 && x <= x1 {
                b2.push_line_segment(x, y0, x, y1, HATCH_LW_PT, col);
            }
        }
    };

    // `/` in canvas coords (+x right, +y down): x + y = const -> unit normal (1/sqrt2, 1/sqrt2)
    let emit_slash = |b2: &mut MeshBuilder2D| {
        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
        let c_min = (x0 + y0) * inv_s2;
        let c_max = (x1 + y1) * inv_s2;
        let k0 = (c_min / HATCH_STEP_PT).ceil() as i64;
        let k1 = (c_max / HATCH_STEP_PT).floor() as i64;
        for k in k0..=k1 {
            let c = k as f64 * HATCH_STEP_PT;
            push_clipped_rect_line(b2, x0, y0, x1, y1, inv_s2, inv_s2, c, HATCH_LW_PT, col);
        }
    };

    // `\` in canvas coords (+x right, +y down): x - y = const -> unit normal (1/sqrt2, -1/sqrt2)
    let emit_backslash = |b2: &mut MeshBuilder2D| {
        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
        let c_min = (x0 - y1) * inv_s2;
        let c_max = (x1 - y0) * inv_s2;
        let k0 = (c_min / HATCH_STEP_PT).ceil() as i64;
        let k1 = (c_max / HATCH_STEP_PT).floor() as i64;
        for k in k0..=k1 {
            let c = k as f64 * HATCH_STEP_PT;
            push_clipped_rect_line(b2, x0, y0, x1, y1, inv_s2, -inv_s2, c, HATCH_LW_PT, col);
        }
    };

    match hatch {
        HatchPattern::None => {}
        HatchPattern::Horizontal => emit_horizontal(b2),
        HatchPattern::Vertical => emit_vertical(b2),
        HatchPattern::Plus => {
            emit_horizontal(b2);
            emit_vertical(b2);
        }
        HatchPattern::Slash => emit_slash(b2),
        HatchPattern::BackSlash => emit_backslash(b2),
        HatchPattern::Cross => {
            emit_slash(b2);
            emit_backslash(b2);
        }
        HatchPattern::Dots => {
            let dx0 = rx + HATCH_DOT_R_PT + 0.15;
            let dx1 = rx + rw - HATCH_DOT_R_PT - 0.15;
            let dy0 = ry + HATCH_DOT_R_PT + 0.15;
            let dy1 = ry + rh - HATCH_DOT_R_PT - 0.15;
            if dx1 >= dx0 && dy1 >= dy0 {
                let step = HATCH_STEP_PT;
                let ky0 = (dy0 / step).ceil() as i64;
                let ky1 = (dy1 / step).floor() as i64;
                let mut emitted = false;
                for ky in ky0..=ky1 {
                    let y = ky as f64 * step;
                    let x_off = if ky.rem_euclid(2) != 0 {
                        0.5 * step
                    } else {
                        0.0
                    };
                    let kx0 = ((dx0 - x_off) / step).ceil() as i64;
                    let kx1 = ((dx1 - x_off) / step).floor() as i64;
                    for kx in kx0..=kx1 {
                        let x = kx as f64 * step + x_off;
                        if x >= dx0 && x <= dx1 && y >= dy0 && y <= dy1 {
                            push_circle_fill(b2, x, y, HATCH_DOT_R_PT, 8, col);
                            emitted = true;
                        }
                    }
                }
                if !emitted && rw >= 3.0 * HATCH_DOT_R_PT && rh >= 3.0 * HATCH_DOT_R_PT {
                    push_circle_fill(b2, rx + 0.5 * rw, ry + 0.5 * rh, HATCH_DOT_R_PT, 8, col);
                }
            }
        }
    }
}

#[inline]
fn point_in_poly_evenodd(px: f64, py: f64, poly: &[(f64, f64)]) -> bool {
    let mut inside = false;
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        if (yi > py) != (yj > py) {
            let x_int = xi + (py - yi) * (xj - xi) / (yj - yi);
            if px < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

#[inline]
fn dist_sq_point_segment(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let dx = bx - ax;
    let dy = by - ay;
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-18 {
        return (px - ax) * (px - ax) + (py - ay) * (py - ay);
    }
    let t = (((px - ax) * dx + (py - ay) * dy) / len_sq).clamp(0.0, 1.0);
    let qx = ax + t * dx;
    let qy = ay + t * dy;
    (px - qx) * (px - qx) + (py - qy) * (py - qy)
}

fn push_clipped_poly_lines(
    b2: &mut MeshBuilder2D,
    poly: &[(f64, f64)],
    nx: f64,
    ny: f64,
    step: f64,
    lw: f64,
    col: [f32; 4],
) {
    let dx = -ny;
    let dy = nx;
    let mut c_min = f64::INFINITY;
    let mut c_max = f64::NEG_INFINITY;
    for &(px, py) in poly {
        let c = nx * px + ny * py;
        c_min = c_min.min(c);
        c_max = c_max.max(c);
    }
    if !c_min.is_finite() || !c_max.is_finite() || c_max <= c_min {
        return;
    }

    let k0 = (c_min / step).ceil() as i64;
    let k1 = (c_max / step).floor() as i64;
    let mut crossings: Vec<f64> = Vec::with_capacity(16);
    let n = poly.len();
    let pad = 0.5 * lw;

    for k in k0..=k1 {
        let c = k as f64 * step;
        crossings.clear();
        for i in 0..n {
            let p0 = poly[i];
            let p1 = poly[(i + 1) % n];
            let d0 = nx * p0.0 + ny * p0.1 - c;
            let d1 = nx * p1.0 + ny * p1.1 - c;
            if (d0 >= 0.0) != (d1 >= 0.0) {
                let denom = d0 - d1;
                if denom.abs() > 1e-15 {
                    let t = (d0 / denom).clamp(0.0, 1.0);
                    let qx = p0.0 + t * (p1.0 - p0.0);
                    let qy = p0.1 + t * (p1.1 - p0.1);
                    crossings.push(dx * qx + dy * qy);
                }
            }
        }
        if crossings.len() < 2 {
            continue;
        }
        crossings.sort_by(|a, b| a.total_cmp(b));
        for pair in crossings.chunks_exact(2) {
            let mut s0 = pair[0];
            let mut s1 = pair[1];
            if s1 - s0 <= 0.5 {
                continue;
            }
            if s1 - s0 > 2.0 * pad + 0.4 {
                s0 += pad;
                s1 -= pad;
            }
            let ax = nx * c + dx * s0;
            let ay = ny * c + dy * s0;
            let bx = nx * c + dx * s1;
            let by = ny * c + dy * s1;
            b2.push_line_segment(ax, ay, bx, by, lw, col);
        }
    }
}

/// Tessellate a [`HatchPattern`] clipped strictly inside an arbitrary simple polygon `poly`.
pub(crate) fn push_hatch_polygon(
    b2: &mut MeshBuilder2D,
    poly: &[(f64, f64)],
    hatch: HatchPattern,
    col: [f32; 4],
) {
    if hatch.is_none()
        || col[3] <= 0.0
        || poly.len() < 3
        || poly.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite())
    {
        return;
    }

    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    match hatch {
        HatchPattern::None => {}
        HatchPattern::Horizontal => {
            push_clipped_poly_lines(b2, poly, 0.0, 1.0, HATCH_STEP_PT, HATCH_LW_PT, col);
        }
        HatchPattern::Vertical => {
            push_clipped_poly_lines(b2, poly, 1.0, 0.0, HATCH_STEP_PT, HATCH_LW_PT, col);
        }
        HatchPattern::Plus => {
            push_clipped_poly_lines(b2, poly, 0.0, 1.0, HATCH_STEP_PT, HATCH_LW_PT, col);
            push_clipped_poly_lines(b2, poly, 1.0, 0.0, HATCH_STEP_PT, HATCH_LW_PT, col);
        }
        HatchPattern::Slash => {
            push_clipped_poly_lines(b2, poly, inv_s2, inv_s2, HATCH_STEP_PT, HATCH_LW_PT, col);
        }
        HatchPattern::BackSlash => {
            push_clipped_poly_lines(b2, poly, inv_s2, -inv_s2, HATCH_STEP_PT, HATCH_LW_PT, col);
        }
        HatchPattern::Cross => {
            push_clipped_poly_lines(b2, poly, inv_s2, inv_s2, HATCH_STEP_PT, HATCH_LW_PT, col);
            push_clipped_poly_lines(b2, poly, inv_s2, -inv_s2, HATCH_STEP_PT, HATCH_LW_PT, col);
        }
        HatchPattern::Dots => {
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            for &(x, y) in poly {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
            let step = HATCH_STEP_PT;
            let min_dist_sq = HATCH_DOT_R_PT * HATCH_DOT_R_PT;
            let ky0 = (min_y / step).ceil() as i64;
            let ky1 = (max_y / step).floor() as i64;
            let n = poly.len();
            for ky in ky0..=ky1 {
                let y = ky as f64 * step;
                let x_off = if ky.rem_euclid(2) != 0 {
                    0.5 * step
                } else {
                    0.0
                };
                let kx0 = ((min_x - x_off) / step).ceil() as i64;
                let kx1 = ((max_x - x_off) / step).floor() as i64;
                for kx in kx0..=kx1 {
                    let x = kx as f64 * step + x_off;
                    if !point_in_poly_evenodd(x, y, poly) {
                        continue;
                    }
                    let mut near_edge = false;
                    for i in 0..n {
                        let a = poly[i];
                        let b = poly[(i + 1) % n];
                        if dist_sq_point_segment(x, y, a.0, a.1, b.0, b.1) < min_dist_sq {
                            near_edge = true;
                            break;
                        }
                    }
                    if !near_edge {
                        push_circle_fill(b2, x, y, HATCH_DOT_R_PT, 8, col);
                    }
                }
            }
        }
    }
}

/// Tessellate meteorological wind barbs (`SeriesSpec::Barbs`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_barbs(
    b2: &mut MeshBuilder2D,
    x: &[f64],
    y: &[f64],
    u: &[f64],
    v: &[f64],
    color: Color,
    length_pt: f64,
    linewidth: f64,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) {
    let n = x.len().min(y.len()).min(u.len()).min(v.len());
    if n == 0 {
        return;
    }
    let col = color_to_arr(color, alpha);
    if col[3] <= 0.0 {
        return;
    }
    let staff_len = if length_pt.is_finite() && length_pt > 0.0 {
        length_pt
    } else {
        15.0
    };
    let lw = if linewidth.is_finite() && linewidth > 0.0 {
        linewidth
    } else {
        0.8
    };
    let sx_dir = if mapper.invert_x { -1.0 } else { 1.0 };
    let sy_dir = if mapper.invert_y { 1.0 } else { -1.0 };

    for i in 0..n {
        let (ui, vi) = (u[i], v[i]);
        if !ui.is_finite() || !vi.is_finite() {
            continue;
        }
        let Some((px, py)) = mapper.map_point(x[i], y[i]) else {
            continue;
        };
        let speed = ui.hypot(vi);
        if speed < 2.5 {
            let calm_r = (0.22 * staff_len).clamp(2.2, 4.5);
            crate::tessellate_v2::push_circle_outline(b2, px, py, calm_r, 24, lw, col);
            continue;
        }

        let vx = ui * sx_dir;
        let vy = vi * sy_dir;
        let vlen = vx.hypot(vy);
        if vlen < 1e-12 || !vlen.is_finite() {
            continue;
        }
        let dx = vx / vlen;
        let dy = vy / vlen;
        // Left-hand normal in data space (+y up => canvas -y when not inverted)
        let perp_x = dy;
        let perp_y = -dx;

        let tip_x = px + dx * staff_len;
        let tip_y = py + dy * staff_len;
        b2.push_line_segment(px, py, tip_x, tip_y, lw, col);

        let rounded = ((speed / 5.0).round() as i32).max(1) * 5;
        let n50 = (rounded / 50) as usize;
        let rem50 = rounded % 50;
        let n10 = (rem50 / 10) as usize;
        let n5 = ((rem50 % 10) / 5) as usize;

        let barb_len = 0.36 * staff_len;
        let half_len = 0.52 * barb_len;
        let slant = 0.14 * staff_len;

        // Compute dynamic spacing so even high wind speeds fit cleanly along the staff.
        let raw_spacing = 0.13 * staff_len;
        let raw_pennant_w = 0.22 * staff_len;
        let raw_need = n50 as f64 * (raw_pennant_w + 0.6 * raw_spacing)
            + n10 as f64 * raw_spacing
            + n5 as f64 * raw_spacing;
        let max_span = 0.85 * staff_len;
        let scale = if raw_need > max_span && raw_need > 1e-9 {
            max_span / raw_need
        } else {
            1.0
        };
        let spacing = raw_spacing * scale;
        let pennant_w = raw_pennant_w * scale;

        let mut cursor = staff_len;
        for _ in 0..n50 {
            let p_tip = (px + dx * cursor, py + dy * cursor);
            let p_base = (
                px + dx * (cursor - pennant_w),
                py + dy * (cursor - pennant_w),
            );
            let p_apex = (
                p_tip.0 + dx * (0.25 * pennant_w) + perp_x * barb_len,
                p_tip.1 + dy * (0.25 * pennant_w) + perp_y * barb_len,
            );
            b2.push_convex_poly(&[p_tip, p_base, p_apex], col);
            cursor -= pennant_w + 0.6 * spacing;
        }

        for _ in 0..n10 {
            let b0x = px + dx * cursor;
            let b0y = py + dy * cursor;
            let b1x = b0x + dx * slant + perp_x * barb_len;
            let b1y = b0y + dy * slant + perp_y * barb_len;
            b2.push_line_segment(b0x, b0y, b1x, b1y, lw, col);
            cursor -= spacing;
        }

        if n5 > 0 {
            if n50 == 0 && n10 == 0 {
                cursor -= 0.75 * spacing;
            }
            let b0x = px + dx * cursor;
            let b0y = py + dy * cursor;
            let b1x = b0x + dx * (0.52 * slant) + perp_x * half_len;
            let b1y = b0y + dy * (0.52 * slant) + perp_y * half_len;
            b2.push_line_segment(b0x, b0y, b1x, b1y, lw, col);
        }
    }
}

/// Tessellate unstructured vertex-colored triangle mesh (`SeriesSpec::TriColor`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_tricolor(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    triangles: Option<&[[u32; 3]]>,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    color_norm: &ColorNorm,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    let n = x.len().min(y.len()).min(z.len());
    if n < 3 {
        return Ok(());
    }
    let owned_tris;
    let tris: &[[u32; 3]] = match triangles {
        Some(t) => t,
        None => {
            owned_tris = delaunay_triangulate(&x[..n], &y[..n]);
            &owned_tris
        }
    };
    if tris.is_empty() {
        return Ok(());
    }

    let cmap = resolve_cmap(spec, colormap);
    let (lo, hi) = resolve_vmin_vmax(&z[..n], vmin, vmax);

    let mut mapped: Vec<Option<(f64, f64, u32)>> = vec![None; n];
    for i in 0..n {
        if !z[i].is_finite() {
            continue;
        }
        if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
            let t = color_norm.normalize(z[i], lo, hi);
            let col = color_to_arr(cmap.sample(t), alpha);
            let vid = b2.push_vert(px, py, col);
            mapped[i] = Some((px, py, vid));
        }
    }

    let draw_fill = alpha > 0.0;
    let draw_edges = edgecolor.is_some() && edgewidth.is_finite() && edgewidth > 0.0;
    let mut seen_edges: HashSet<(u32, u32)> = if draw_edges {
        HashSet::with_capacity(tris.len() * 2)
    } else {
        HashSet::new()
    };
    let ecol = edgecolor
        .map(|ec| color_to_arr(ec, alpha))
        .unwrap_or([0.0; 4]);

    for &[i0, i1, i2] in tris {
        let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
        if u0 >= n || u1 >= n || u2 >= n {
            continue;
        }
        if let (Some(p0), Some(p1), Some(p2)) = (mapped[u0], mapped[u1], mapped[u2]) {
            if draw_fill {
                b2.push_tri(p0.2, p1.2, p2.2);
            }
            if draw_edges && ecol[3] > 0.0 {
                for (a, b, pa, pb) in [
                    (i0, i1, (p0.0, p0.1), (p1.0, p1.1)),
                    (i1, i2, (p1.0, p1.1), (p2.0, p2.1)),
                    (i2, i0, (p2.0, p2.1), (p0.0, p0.1)),
                ] {
                    let key = if a < b { (a, b) } else { (b, a) };
                    if seen_edges.insert(key) {
                        b2.push_line_segment(pa.0, pa.1, pb.0, pb.1, edgewidth, ecol);
                    }
                }
            }
        }
    }
    Ok(())
}

/// Tessellate unstructured triangular contours (`SeriesSpec::TriContour`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_tricontour(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    triangles: Option<&[[u32; 3]]>,
    levels: &[f64],
    filled: bool,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    linewidth: f64,
    alpha: f32,
    color_norm: &ColorNorm,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    let n = x.len().min(y.len()).min(z.len());
    if n < 3 {
        return Ok(());
    }
    let owned_tris;
    let tris: &[[u32; 3]] = match triangles {
        Some(t) => t,
        None => {
            owned_tris = delaunay_triangulate(&x[..n], &y[..n]);
            &owned_tris
        }
    };
    if tris.is_empty() {
        return Ok(());
    }

    let cmap = resolve_cmap(spec, colormap);
    let (zmin, zmax) = resolve_vmin_vmax(&z[..n], None, None);

    let mut resolved_levels: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved_levels.sort_by(|a, b| a.total_cmp(b));
    resolved_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    if resolved_levels.is_empty() || (filled && resolved_levels.len() < 2) {
        let nice: Vec<f64> = plotato_core::compute_ticks(zmin, zmax, &ScaleKind::Linear, 9)
            .major
            .into_iter()
            .map(|t| t.value)
            .filter(|v| v.is_finite())
            .collect();
        if nice.len() >= 2 {
            resolved_levels = nice;
        } else {
            let n_auto = 8usize;
            let span = if (zmax - zmin).abs() < 1e-15 {
                1.0
            } else {
                zmax - zmin
            };
            resolved_levels = (0..=n_auto)
                .map(|i| zmin + span * (i as f64 / n_auto as f64))
                .collect();
        }
    }

    let default_vmin = resolved_levels.first().copied().unwrap_or(zmin);
    let default_vmax = resolved_levels.last().copied().unwrap_or(zmax);
    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

    if filled {
        let bands =
            compute_tricontour_filled_bands(&x[..n], &y[..n], &z[..n], tris, &resolved_levels);
        for (band_idx, band_tris) in bands {
            if band_idx + 1 >= resolved_levels.len() {
                continue;
            }
            let mid = 0.5 * (resolved_levels[band_idx] + resolved_levels[band_idx + 1]);
            let col = color_to_arr(cmap.sample(color_norm.normalize(mid, lo, hi)), alpha);
            if col[3] <= 0.0 {
                continue;
            }
            for [p0, p1, p2] in band_tris {
                if let (Some(q0), Some(q1), Some(q2)) = (
                    mapper.map_point(p0[0], p0[1]),
                    mapper.map_point(p1[0], p1[1]),
                    mapper.map_point(p2[0], p2[1]),
                ) {
                    let v0 = b2.push_vert(q0.0, q0.1, col);
                    let v1 = b2.push_vert(q1.0, q1.1, col);
                    let v2 = b2.push_vert(q2.0, q2.1, col);
                    b2.push_tri(v0, v1, v2);
                }
            }
        }
    } else {
        let contour_levels = compute_tricontours(&x[..n], &y[..n], &z[..n], tris, &resolved_levels);
        let lw = if linewidth.is_finite() {
            linewidth.max(0.5)
        } else {
            0.8
        };
        let neg_dashed = colormap.starts_with("__mono_dash_");
        let mut run = Vec::new();
        for cl in contour_levels {
            let col = color_to_arr(cmap.sample(color_norm.normalize(cl.level, lo, hi)), alpha);
            if col[3] <= 0.0 {
                continue;
            }
            let ls = if neg_dashed && cl.level < 0.0 {
                LineStyle::Dashed
            } else {
                LineStyle::Solid
            };
            for poly in &cl.polylines {
                run.clear();
                for &[px, py] in poly {
                    if let Some(mp) = mapper.map_point(px, py) {
                        run.push(mp);
                    } else if run.len() >= 2 {
                        b2.push_polyline(&run, lw, ls, col);
                        run.clear();
                    } else {
                        run.clear();
                    }
                }
                if run.len() >= 2 {
                    b2.push_polyline(&run, lw, ls, col);
                }
            }
        }
    }
    Ok(())
}

/// Render secondary axis spines, outward ticks, tick labels, and positioned axis labels.
pub(crate) fn tessellate_secondary_axes(sb: &mut SceneBuilder<'_>, ax: &AxesSpec, al: &AxesLayout) {
    if al.secondary_axes.is_empty() {
        return;
    }

    let pb = al.plot_box;
    let theme = sb.theme;
    let mapper = DataMapper2D {
        plot_box: pb,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    };

    let tick_mark = match theme.tick_direction {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };
    let is_pie_only = !ax.series.is_empty()
        && ax
            .series
            .iter()
            .all(|s| matches!(s, plotato_core::SeriesSpec::Pie { .. }));
    let hides_cartesian = matches!(
        ax.projection,
        AxesProjection::Polar
            | AxesProjection::Geo { .. }
            | AxesProjection::Globe3D { .. }
            | AxesProjection::Taylor { .. }
    ) || is_pie_only;

    let xtick_space = if al.show_x_ticklabels && !al.x_ticks.major.is_empty() {
        let theta = ax.config.tick_rotation_x.to_radians().abs();
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let max_h = al
            .x_ticks
            .major
            .iter()
            .map(|t| {
                let (tw, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
                tw * sin_t + th * cos_t
            })
            .fold(0.0_f64, f64::max);
        tick_mark + theme.tick_major_pad + max_h
    } else if !hides_cartesian && !al.x_ticks.major.is_empty() {
        tick_mark
    } else {
        0.0
    };

    let xlabel_space = al
        .xlabel
        .as_ref()
        .map(|lbl| {
            let (_, h) = estimate_text_size(&lbl.text, theme.label_size, false);
            theme.label_pad + h
        })
        .unwrap_or(0.0);

    let ytick_space = if al.show_y_ticklabels && !al.y_ticks.major.is_empty() {
        let max_w = al
            .y_ticks
            .major
            .iter()
            .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).0)
            .fold(0.0_f64, f64::max);
        tick_mark + theme.tick_major_pad + max_w
    } else if !hides_cartesian && !al.y_ticks.major.is_empty() {
        tick_mark
    } else {
        0.0
    };

    let ylabel_space = al
        .ylabel
        .as_ref()
        .map(|lbl| {
            let (_, h) = estimate_text_size(&lbl.text, theme.label_size, false);
            theme.label_pad + h
        })
        .unwrap_or(0.0);

    let twin_x_space = al
        .twin_x
        .as_deref()
        .map(|tx| {
            let ts = if !tx.ticks.major.is_empty() {
                let max_w = tx
                    .ticks
                    .major
                    .iter()
                    .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).0)
                    .fold(0.0_f64, f64::max);
                tick_mark + theme.tick_major_pad + max_w
            } else {
                0.0
            };
            let ls = tx
                .label
                .as_ref()
                .map(|lbl| {
                    let (_, h) = estimate_text_size(&lbl.text, theme.label_size, false);
                    theme.label_pad + h
                })
                .unwrap_or(0.0);
            ts + ls
        })
        .unwrap_or(0.0);

    let twin_y_space = al
        .twin_y
        .as_deref()
        .map(|ty| {
            let ts = if !ty.ticks.major.is_empty() {
                let max_h = ty
                    .ticks
                    .major
                    .iter()
                    .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).1)
                    .fold(0.0_f64, f64::max);
                tick_mark + theme.tick_major_pad + max_h
            } else {
                0.0
            };
            let ls = ty
                .label
                .as_ref()
                .map(|lbl| {
                    let (_, h) = estimate_text_size(&lbl.text, theme.label_size, false);
                    theme.label_pad + h
                })
                .unwrap_or(0.0);
            ts + ls
        })
        .unwrap_or(0.0);

    let mut top_off = twin_y_space;
    let mut right_off = twin_x_space;
    let mut bottom_off = xtick_space + xlabel_space;
    let mut left_off = ytick_space + ylabel_space;

    let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
    let edge_lw = theme.axes_linewidth;
    let hw = 0.5 * edge_lw;
    let tick_col = color_to_arr(theme.tick_color, 1.0);
    let tick_len = theme.tick_major_size;
    let tick_lw = theme.tick_major_width;

    for sec in &al.secondary_axes {
        let horizontal = matches!(sec.side, Side::Top | Side::Bottom);
        let sec_tick_space = if sec.ticks.is_empty() {
            0.0
        } else if horizontal {
            let max_h = sec
                .ticks
                .iter()
                .map(|(_, lbl)| estimate_text_size(lbl, theme.tick_label_size, false).1)
                .fold(0.0_f64, f64::max);
            tick_mark + theme.tick_major_pad + max_h
        } else {
            let max_w = sec
                .ticks
                .iter()
                .map(|(_, lbl)| estimate_text_size(lbl, theme.tick_label_size, false).0)
                .fold(0.0_f64, f64::max);
            tick_mark + theme.tick_major_pad + max_w
        };

        // Draw spine baseline for this secondary axis
        if edge_lw > 0.0 && edge_col[3] > 0.0 {
            match sec.side {
                Side::Top => {
                    let y = pb.y - top_off;
                    sb.b2
                        .push_line_segment(pb.x - hw, y, pb.right() + hw, y, edge_lw, edge_col);
                }
                Side::Bottom => {
                    let y = pb.bottom() + bottom_off;
                    sb.b2
                        .push_line_segment(pb.x - hw, y, pb.right() + hw, y, edge_lw, edge_col);
                }
                Side::Right => {
                    let x = pb.right() + right_off;
                    sb.b2
                        .push_line_segment(x, pb.y - hw, x, pb.bottom() + hw, edge_lw, edge_col);
                }
                Side::Left => {
                    let x = pb.x - left_off;
                    sb.b2
                        .push_line_segment(x, pb.y - hw, x, pb.bottom() + hw, edge_lw, edge_col);
                }
            }
        }

        // Draw outward ticks and tick labels
        for (val, tick_lbl) in &sec.ticks {
            if !val.is_finite() {
                continue;
            }
            let (_, th) = estimate_text_size(tick_lbl, theme.tick_label_size, false);
            match sec.side {
                Side::Top => {
                    let px = mapper.map_x(*val);
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    let base_y = pb.y - top_off;
                    sb.b2
                        .push_line_segment(px, base_y, px, base_y - tick_len, tick_lw, tick_col);
                    if !tick_lbl.is_empty() {
                        sb.labels.push(TextLabel {
                            text: tick_lbl.clone(),
                            x_pt: px,
                            y_pt: base_y - tick_mark - theme.tick_major_pad - 0.5 * th,
                            font_size_pt: theme.tick_label_size,
                            weight: FontWeight::Normal,
                            color: theme.tick_color,
                            align: TextAlign::Center,
                            rotation_deg: 0.0,
                            border_color: None,
                            border_width_pt: 0.0,
                            bbox: None,
                            linespacing: None,
                            italic: false,
                        });
                    }
                }
                Side::Bottom => {
                    let px = mapper.map_x(*val);
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    let base_y = pb.bottom() + bottom_off;
                    sb.b2
                        .push_line_segment(px, base_y, px, base_y + tick_len, tick_lw, tick_col);
                    if !tick_lbl.is_empty() {
                        sb.labels.push(TextLabel {
                            text: tick_lbl.clone(),
                            x_pt: px,
                            y_pt: base_y + tick_mark + theme.tick_major_pad + 0.5 * th,
                            font_size_pt: theme.tick_label_size,
                            weight: FontWeight::Normal,
                            color: theme.tick_color,
                            align: TextAlign::Center,
                            rotation_deg: 0.0,
                            border_color: None,
                            border_width_pt: 0.0,
                            bbox: None,
                            linespacing: None,
                            italic: false,
                        });
                    }
                }
                Side::Right => {
                    let py = mapper.map_y(*val);
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    let base_x = pb.right() + right_off;
                    sb.b2
                        .push_line_segment(base_x, py, base_x + tick_len, py, tick_lw, tick_col);
                    if !tick_lbl.is_empty() {
                        sb.labels.push(TextLabel {
                            text: tick_lbl.clone(),
                            x_pt: base_x + tick_mark + theme.tick_major_pad,
                            y_pt: py,
                            font_size_pt: theme.tick_label_size,
                            weight: FontWeight::Normal,
                            color: theme.tick_color,
                            align: TextAlign::Left,
                            rotation_deg: 0.0,
                            border_color: None,
                            border_width_pt: 0.0,
                            bbox: None,
                            linespacing: None,
                            italic: false,
                        });
                    }
                }
                Side::Left => {
                    let py = mapper.map_y(*val);
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    let base_x = pb.x - left_off;
                    sb.b2
                        .push_line_segment(base_x, py, base_x - tick_len, py, tick_lw, tick_col);
                    if !tick_lbl.is_empty() {
                        sb.labels.push(TextLabel {
                            text: tick_lbl.clone(),
                            x_pt: base_x - tick_mark - theme.tick_major_pad,
                            y_pt: py,
                            font_size_pt: theme.tick_label_size,
                            weight: FontWeight::Normal,
                            color: theme.tick_color,
                            align: TextAlign::Right,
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

        let sec_label_space = sec
            .label
            .as_ref()
            .map(|lbl| {
                push_positioned_label(&mut sb.labels, lbl);
                let (_, h) = estimate_text_size(&lbl.text, theme.label_size, false);
                theme.label_pad + h
            })
            .unwrap_or(0.0);

        let total = sec_tick_space + sec_label_space;
        match sec.side {
            Side::Top => top_off += total,
            Side::Right => right_off += total,
            Side::Bottom => bottom_off += total,
            Side::Left => left_off += total,
        }
    }
}

struct OrthoBasis {
    view_dir: [f64; 3],
    east: [f64; 3],
    north: [f64; 3],
}

impl OrthoBasis {
    fn new(center_lon: f64, center_lat: f64) -> Option<Self> {
        if !center_lon.is_finite() || !center_lat.is_finite() {
            return None;
        }
        let lon0 = center_lon.to_radians();
        let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
        Some(Self {
            view_dir: [lat0.cos() * lon0.cos(), lat0.cos() * lon0.sin(), lat0.sin()],
            east: [-lon0.sin(), lon0.cos(), 0.0],
            north: [
                -lat0.sin() * lon0.cos(),
                -lat0.sin() * lon0.sin(),
                lat0.cos(),
            ],
        })
    }

    #[inline]
    fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    #[inline]
    fn project(&self, p: [f64; 3]) -> [f64; 2] {
        [Self::dot3(p, self.east), Self::dot3(p, self.north)]
    }

    #[inline]
    fn horizon_intersection(&self, a: [f64; 3], da: f64, b: [f64; 3], db: f64) -> [f64; 2] {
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
        let q = self.project(p);
        let len = q[0].hypot(q[1]).max(1e-12);
        [q[0] / len, q[1] / len]
    }

    #[inline]
    fn inverse_horizon_lonlat(&self, x: f64, y: f64) -> (f64, f64) {
        let p3 = [
            x * self.east[0] + y * self.north[0],
            x * self.east[1] + y * self.north[1],
            x * self.east[2] + y * self.north[2],
        ];
        let lat_deg = p3[2].clamp(-1.0, 1.0).asin().to_degrees();
        let lon_deg = p3[1].atan2(p3[0]).to_degrees();
        (lon_deg, lat_deg)
    }
}

pub(crate) struct ClippedOrthoPoly {
    pub fills: Vec<Vec<[f64; 2]>>,
    pub arcs: Vec<Vec<[f64; 2]>>,
}

/// Exact front-hemisphere clip of a spherical `(lon_deg, lat_deg)` polygon under Orthographic
/// projection, closing horizon crossings smoothly along the circular limb inside land.
pub(crate) fn orthographic_clip_polygon(
    poly: &[(f64, f64)],
    center_lon: f64,
    center_lat: f64,
) -> ClippedOrthoPoly {
    let Some(basis) = OrthoBasis::new(center_lon, center_lat) else {
        return ClippedOrthoPoly {
            fills: Vec::new(),
            arcs: Vec::new(),
        };
    };

    let mut n = poly.len();
    if n >= 2
        && (poly[0].0 - poly[n - 1].0).abs() < 1e-9
        && (poly[0].1 - poly[n - 1].1).abs() < 1e-9
    {
        n -= 1;
    }
    if n < 3 {
        return ClippedOrthoPoly {
            fills: Vec::new(),
            arcs: Vec::new(),
        };
    }

    let pts3: Vec<[f64; 3]> = poly[..n]
        .iter()
        .map(|&(lon, lat)| lonlat_to_sphere3d(lon, lat, 1.0))
        .collect();
    let dots: Vec<f64> = pts3
        .iter()
        .map(|&p| OrthoBasis::dot3(p, basis.view_dir))
        .collect();

    if dots.iter().all(|&d| d < 0.0) {
        return ClippedOrthoPoly {
            fills: Vec::new(),
            arcs: Vec::new(),
        };
    }

    if dots.iter().all(|&d| d >= 0.0) {
        let mut ring: Vec<[f64; 2]> = pts3.iter().map(|&p| basis.project(p)).collect();
        ring.push(ring[0]);

        let mut arcs = Vec::new();
        let mut cur_arc: Vec<[f64; 2]> = Vec::new();
        for i in 0..n {
            let j = (i + 1) % n;
            // Skip artificial pole-cut segments in Antarctica
            if poly[i].1 <= -89.9 || poly[j].1 <= -89.9 {
                if cur_arc.len() >= 2 {
                    arcs.push(std::mem::take(&mut cur_arc));
                } else {
                    cur_arc.clear();
                }
                continue;
            }
            if cur_arc.is_empty() {
                cur_arc.push(ring[i]);
            }
            cur_arc.push(ring[j]);
        }
        if cur_arc.len() >= 2 {
            arcs.push(cur_arc);
        }

        return ClippedOrthoPoly {
            fills: vec![ring],
            arcs,
        };
    }

    let start = dots.iter().position(|&d| d < 0.0).unwrap_or(0);
    let mut front_arcs: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut stroke_arcs: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut cur_arc: Vec<[f64; 2]> = Vec::new();
    let mut cur_stroke: Vec<[f64; 2]> = Vec::new();

    for k in 0..n {
        let i = (start + k) % n;
        let j = (start + k + 1) % n;
        let da = dots[i];
        let db = dots[j];
        let pa = pts3[i];
        let pb = pts3[j];
        let is_pole_cut = poly[i].1 <= -89.9 || poly[j].1 <= -89.9;

        if da < 0.0 && db >= 0.0 {
            let q_int = basis.horizon_intersection(pa, da, pb, db);
            let q_b = basis.project(pb);
            cur_arc = vec![q_int];
            if (q_b[0] - q_int[0]).hypot(q_b[1] - q_int[1]) > 1e-9 {
                cur_arc.push(q_b);
            }
            if !is_pole_cut {
                cur_stroke = vec![q_int];
                if (q_b[0] - q_int[0]).hypot(q_b[1] - q_int[1]) > 1e-9 {
                    cur_stroke.push(q_b);
                }
            } else {
                cur_stroke.clear();
            }
        } else if da >= 0.0 && db >= 0.0 {
            let q_b = basis.project(pb);
            if cur_arc
                .last()
                .is_none_or(|p| (q_b[0] - p[0]).hypot(q_b[1] - p[1]) > 1e-9)
            {
                cur_arc.push(q_b);
            }
            if is_pole_cut {
                if cur_stroke.len() >= 2 {
                    stroke_arcs.push(std::mem::take(&mut cur_stroke));
                } else {
                    cur_stroke.clear();
                }
            } else {
                if cur_stroke.is_empty() {
                    cur_stroke.push(basis.project(pa));
                }
                if cur_stroke
                    .last()
                    .is_none_or(|p| (q_b[0] - p[0]).hypot(q_b[1] - p[1]) > 1e-9)
                {
                    cur_stroke.push(q_b);
                }
            }
        } else if da >= 0.0 && db < 0.0 {
            let q_int = basis.horizon_intersection(pa, da, pb, db);
            if cur_arc
                .last()
                .is_none_or(|p| (q_int[0] - p[0]).hypot(q_int[1] - p[1]) > 1e-9)
            {
                cur_arc.push(q_int);
            }
            if cur_arc.len() >= 2 {
                front_arcs.push(std::mem::take(&mut cur_arc));
            } else {
                cur_arc.clear();
            }
            if !is_pole_cut {
                if cur_stroke.is_empty() {
                    cur_stroke.push(basis.project(pa));
                }
                if cur_stroke
                    .last()
                    .is_none_or(|p| (q_int[0] - p[0]).hypot(q_int[1] - p[1]) > 1e-9)
                {
                    cur_stroke.push(q_int);
                }
            }
            if cur_stroke.len() >= 2 {
                stroke_arcs.push(std::mem::take(&mut cur_stroke));
            } else {
                cur_stroke.clear();
            }
        }
    }

    let m = front_arcs.len();
    if m == 0 {
        return ClippedOrthoPoly {
            fills: Vec::new(),
            arcs: stroke_arcs,
        };
    }

    let k2 = 2 * m;
    let mut angles = Vec::with_capacity(k2);
    for arc in &front_arcs {
        let p0 = arc[0];
        let p1 = *arc.last().unwrap();
        angles.push(p0[1].atan2(p0[0]).rem_euclid(TAU));
        angles.push(p1[1].atan2(p1[0]).rem_euclid(TAU));
    }

    let mut sorted: Vec<usize> = (0..k2).collect();
    sorted.sort_by(|&a, &b| angles[a].total_cmp(&angles[b]));

    let ring_slice = &poly[..n];
    let mut even_score = 0.0_f64;
    let mut odd_score = 0.0_f64;
    for idx in 0..k2 {
        let u = sorted[idx];
        let v = sorted[(idx + 1) % k2];
        let d_ccw = if idx + 1 < k2 {
            (angles[v] - angles[u]).max(0.0)
        } else {
            (TAU - angles[u] + angles[v]).max(0.0)
        };
        if d_ccw <= 1e-12 {
            continue;
        }
        let mut hits = 0usize;
        for &frac in &[0.25_f64, 0.50, 0.75] {
            let mid = angles[u] + frac * d_ccw;
            let (mlon, mlat) = basis.inverse_horizon_lonlat(mid.cos(), mid.sin());
            if point_in_single_poly(mlon, mlat, ring_slice) {
                hits += 1;
            }
        }
        if hits > 0 {
            let w = (hits as f64 / 3.0) * d_ccw;
            if idx.is_multiple_of(2) {
                even_score += w;
            } else {
                odd_score += w;
            }
        }
    }

    let start_parity = if m == 1 && (even_score - odd_score).abs() < 1e-12 {
        let d0 = (angles[sorted[1]] - angles[sorted[0]]).max(0.0);
        let d1 = (TAU - d0).max(0.0);
        if d0 <= d1 { 0 } else { 1 }
    } else if even_score >= odd_score {
        0
    } else {
        1
    };

    let mut partner = vec![(0usize, 0.0_f64); k2];
    for idx in (start_parity..k2).step_by(2) {
        let next_idx = (idx + 1) % k2;
        let u = sorted[idx];
        let v = sorted[next_idx];
        let d_ccw = if next_idx > idx {
            (angles[v] - angles[u]).max(0.0)
        } else {
            (TAU - angles[u] + angles[v]).max(0.0)
        };
        partner[u] = (v, d_ccw);
        partner[v] = (u, -d_ccw);
    }

    let mut visited = vec![false; m];
    let mut fills = Vec::new();
    for start_arc in 0..m {
        if visited[start_arc] {
            continue;
        }
        let mut ring = Vec::new();
        let mut cur_ep = 2 * start_arc;
        loop {
            let cur_arc = cur_ep / 2;
            if visited[cur_arc] {
                break;
            }
            visited[cur_arc] = true;
            if cur_ep.is_multiple_of(2) {
                ring.extend_from_slice(&front_arcs[cur_arc]);
            } else {
                ring.extend(front_arcs[cur_arc].iter().rev().copied());
            }
            let exit_ep = cur_ep ^ 1;
            let (next_ep, sweep) = partner[exit_ep];
            let a0 = angles[exit_ep];
            let n_steps = ((sweep.abs().to_degrees() / 3.0).ceil() as usize).clamp(1, 64);
            for step in 1..n_steps {
                let a = a0 + sweep * (step as f64) / (n_steps as f64);
                ring.push([a.cos(), a.sin()]);
            }
            cur_ep = next_ep;
        }
        if ring.len() >= 3 {
            fills.push(ring);
        }
    }

    ClippedOrthoPoly {
        fills,
        arcs: stroke_arcs,
    }
}

pub(crate) fn orthographic_clip_polyline(
    pts: &[(f64, f64)],
    center_lon: f64,
    center_lat: f64,
) -> Vec<Vec<[f64; 2]>> {
    let Some(basis) = OrthoBasis::new(center_lon, center_lat) else {
        return Vec::new();
    };
    let mut segs: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut cur: Vec<[f64; 2]> = Vec::new();

    for pair in pts.windows(2) {
        let (lon0, lat0) = pair[0];
        let (lon1, lat1) = pair[1];
        if !lon0.is_finite() || !lat0.is_finite() || !lon1.is_finite() || !lat1.is_finite() {
            if cur.len() >= 2 {
                segs.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
            continue;
        }
        let pa = lonlat_to_sphere3d(lon0, lat0, 1.0);
        let pb = lonlat_to_sphere3d(lon1, lat1, 1.0);
        let da = OrthoBasis::dot3(pa, basis.view_dir);
        let db = OrthoBasis::dot3(pb, basis.view_dir);

        if da >= 0.0 && db >= 0.0 {
            if cur.is_empty() {
                cur.push(basis.project(pa));
            }
            cur.push(basis.project(pb));
        } else if da >= 0.0 && db < 0.0 {
            if cur.is_empty() {
                cur.push(basis.project(pa));
            }
            cur.push(basis.horizon_intersection(pa, da, pb, db));
            if cur.len() >= 2 {
                segs.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        } else if da < 0.0 && db >= 0.0 {
            cur.clear();
            cur.push(basis.horizon_intersection(pa, da, pb, db));
            cur.push(basis.project(pb));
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

fn point_in_single_poly(lon_deg: f64, lat_deg: f64, poly: &[(f64, f64)]) -> bool {
    if !lon_deg.is_finite() || !lat_deg.is_finite() || !(-90.0..=90.0).contains(&lat_deg) {
        return false;
    }
    if lat_deg <= -89.99 && poly.iter().any(|&(_, lat)| lat <= -89.9) {
        return true;
    }
    let lon = (lon_deg + 180.0).rem_euclid(360.0) - 180.0;
    let mut inside = false;
    let n = poly.len();
    for i in 0..n {
        let (x1, y1) = poly[i];
        let (x2, y2) = poly[(i + 1) % n];
        if (y1 > lat_deg) != (y2 > lat_deg) {
            let x_intersect = x1 + (lat_deg - y1) * (x2 - x1) / (y2 - y1);
            if lon < x_intersect {
                inside = !inside;
            }
        }
    }
    inside
}

/// Compute Taylor diagram origin `(cx, cy)` and radius `outer_r` in canvas points inside `plot_box`.
pub fn taylor_circle_geometry(plot_box: Rect, quadrant: u8) -> (f64, f64, f64) {
    let pb = plot_box;
    if quadrant == 2 {
        let pad_x = (0.05 * pb.width).clamp(10.0, 18.0);
        let pad_top = (0.07 * pb.height).clamp(10.0, 18.0);
        let pad_bot = (0.07 * pb.height).clamp(10.0, 16.0);
        let avail_w = (pb.width - 2.0 * pad_x).max(10.0);
        let avail_h = (pb.height - pad_top - pad_bot).max(10.0);
        let outer_r = (0.5 * avail_w).min(avail_h);
        let cx = pb.center_x();
        let cy = pb.y + pad_top + outer_r + 0.5 * (avail_h - outer_r);
        (cx, cy, outer_r)
    } else if quadrant >= 3 {
        let pad_x = (0.07 * pb.width).clamp(12.0, 22.0);
        let pad_y = (0.07 * pb.height).clamp(12.0, 22.0);
        let avail_w = (pb.width - 2.0 * pad_x).max(10.0);
        let avail_h = (pb.height - 2.0 * pad_y).max(10.0);
        let outer_r = 0.5 * avail_w.min(avail_h);
        (pb.center_x(), pb.center_y(), outer_r)
    } else {
        let pad_left = (0.095 * pb.width).clamp(18.0, 26.0);
        let pad_right = (0.095 * pb.width).clamp(18.0, 28.0);
        let pad_top = (0.055 * pb.height).clamp(10.0, 15.0);
        let pad_bot = (0.065 * pb.height).clamp(12.0, 18.0);
        let avail_w = (pb.width - pad_left - pad_right).max(10.0);
        let avail_h = (pb.height - pad_top - pad_bot).max(10.0);
        let outer_r = avail_w.min(avail_h);
        let cx = pb.x + pad_left + 0.5 * (avail_w - outer_r);
        let cy = pb.bottom() - pad_bot - 0.5 * (avail_h - outer_r);
        (cx, cy, outer_r)
    }
}

/// Taylor coordinate mapper `(x, y)` in standard-deviation space -> canvas `(px, py)`.
pub(crate) struct TaylorMapper {
    pub cx: f64,
    pub cy: f64,
    pub outer_r: f64,
    pub smax: f64,
    pub quadrant: u8,
}

impl TaylorMapper {
    pub(crate) fn new(plot_box: Rect, y_bounds: (f64, f64), quadrant: u8) -> Self {
        let (cx, cy, outer_r) = taylor_circle_geometry(plot_box, quadrant);
        let smax = y_bounds.1.abs().max(1e-12);
        Self {
            cx,
            cy,
            outer_r,
            smax,
            quadrant,
        }
    }

    #[inline]
    pub(crate) fn map_xy(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        if !x.is_finite() || !y.is_finite() || self.outer_r <= 0.0 {
            return None;
        }
        Some((
            self.cx + (x / self.smax) * self.outer_r,
            self.cy - (y / self.smax) * self.outer_r,
        ))
    }

    #[inline]
    pub(crate) fn contains_data(&self, x: f64, y: f64) -> bool {
        if !x.is_finite() || !y.is_finite() {
            return false;
        }
        let eps = self.smax * 1e-6;
        match self.quadrant {
            1 => {
                if x < -eps || y < -eps {
                    return false;
                }
            }
            2 => {
                if y < -eps {
                    return false;
                }
            }
            3 => {
                if x > eps && y < -eps {
                    return false;
                }
            }
            _ => {}
        }
        x * x + y * y <= (self.smax + eps) * (self.smax + eps)
    }
}

fn clip_segment_to_convex_taylor(
    p0: (f64, f64),
    p1: (f64, f64),
    smax: f64,
    min_x: Option<f64>,
    max_x: Option<f64>,
    min_y: Option<f64>,
    max_y: Option<f64>,
) -> Option<((f64, f64), (f64, f64))> {
    if !p0.0.is_finite() || !p0.1.is_finite() || !p1.0.is_finite() || !p1.1.is_finite() {
        return None;
    }
    let dx = p1.0 - p0.0;
    let dy = p1.1 - p0.1;
    let mut t_lo = 0.0_f64;
    let mut t_hi = 1.0_f64;
    let eps = smax * 1e-9;

    let clip_bound =
        |v0: f64, dv: f64, bound: f64, keep_ge: bool, t_lo: &mut f64, t_hi: &mut f64| -> bool {
            if dv.abs() < 1e-18 {
                return if keep_ge { v0 >= bound } else { v0 <= bound };
            }
            let t_hit = (bound - v0) / dv;
            if (dv > 0.0) == keep_ge {
                *t_lo = t_lo.max(t_hit);
            } else {
                *t_hi = t_hi.min(t_hit);
            }
            *t_lo <= *t_hi
        };

    if let Some(v) = min_x
        && !clip_bound(p0.0, dx, v, true, &mut t_lo, &mut t_hi)
    {
        return None;
    }
    if let Some(v) = max_x
        && !clip_bound(p0.0, dx, v, false, &mut t_lo, &mut t_hi)
    {
        return None;
    }
    if let Some(v) = min_y
        && !clip_bound(p0.1, dy, v, true, &mut t_lo, &mut t_hi)
    {
        return None;
    }
    if let Some(v) = max_y
        && !clip_bound(p0.1, dy, v, false, &mut t_lo, &mut t_hi)
    {
        return None;
    }

    // Circle clip: |p0 + t * d|^2 <= (smax + eps)^2
    let r_lim = smax + eps;
    let a = dx * dx + dy * dy;
    let b = 2.0 * (p0.0 * dx + p0.1 * dy);
    let c = p0.0 * p0.0 + p0.1 * p0.1 - r_lim * r_lim;
    if a < 1e-18 {
        if c > 0.0 {
            return None;
        }
    } else {
        let disc = b * b - 4.0 * a * c;
        if disc < 0.0 {
            return None;
        }
        let sq = disc.sqrt();
        let inv2a = 0.5 / a;
        let r0 = (-b - sq) * inv2a;
        let r1 = (-b + sq) * inv2a;
        t_lo = t_lo.max(r0.min(r1));
        t_hi = t_hi.min(r0.max(r1));
        if t_lo > t_hi {
            return None;
        }
    }

    Some((
        (p0.0 + t_lo * dx, p0.1 + t_lo * dy),
        (p0.0 + t_hi * dx, p0.1 + t_hi * dy),
    ))
}

/// Clip a data-space segment `(p0, p1)` strictly to the Taylor domain for `quadrant` 1..=4.
fn clip_segment_to_taylor_multi(
    p0: (f64, f64),
    p1: (f64, f64),
    smax: f64,
    quadrant: u8,
) -> ([Option<((f64, f64), (f64, f64))>; 2], usize) {
    let eps = smax * 1e-9;
    match quadrant {
        1 => (
            [
                clip_segment_to_convex_taylor(p0, p1, smax, Some(-eps), None, Some(-eps), None),
                None,
            ],
            1,
        ),
        2 => (
            [
                clip_segment_to_convex_taylor(p0, p1, smax, None, None, Some(-eps), None),
                None,
            ],
            1,
        ),
        3 => {
            let top = clip_segment_to_convex_taylor(p0, p1, smax, None, None, Some(-eps), None);
            let q3 = clip_segment_to_convex_taylor(p0, p1, smax, None, Some(eps), None, Some(eps));
            match (top, q3) {
                (Some(a), Some(b)) => {
                    if (a.1.0 - b.0.0).hypot(a.1.1 - b.0.1) < smax * 1e-6 {
                        ([Some((a.0, b.1)), None], 1)
                    } else if (b.1.0 - a.0.0).hypot(b.1.1 - a.0.1) < smax * 1e-6 {
                        ([Some((b.0, a.1)), None], 1)
                    } else {
                        ([Some(a), Some(b)], 2)
                    }
                }
                (Some(a), None) => ([Some(a), None], 1),
                (None, Some(b)) => ([Some(b), None], 1),
                (None, None) => ([None, None], 0),
            }
        }
        _ => (
            [
                clip_segment_to_convex_taylor(p0, p1, smax, None, None, None, None),
                None,
            ],
            1,
        ),
    }
}

fn clip_segment_to_taylor(
    p0: (f64, f64),
    p1: (f64, f64),
    smax: f64,
    quadrant: u8,
) -> Option<((f64, f64), (f64, f64))> {
    clip_segment_to_taylor_multi(p0, p1, smax, quadrant).0[0]
}

fn push_taylor_arc(
    b2: &mut MeshBuilder2D,
    cx: f64,
    cy: f64,
    r_pt: f64,
    theta_start: f64,
    theta_end: f64,
    segs: usize,
    lw: f64,
    linestyle: LineStyle,
    col: [f32; 4],
) {
    if !r_pt.is_finite() || r_pt <= 0.5 || col[3] <= 0.0 || lw <= 0.0 {
        return;
    }
    let segs = segs.max(16);
    let mut pts = Vec::with_capacity(segs + 1);
    for i in 0..=segs {
        let t = theta_start + (theta_end - theta_start) * (i as f64 / segs as f64);
        let (st, ct) = t.sin_cos();
        pts.push((cx + r_pt * ct, cy - r_pt * st));
    }
    b2.push_polyline(&pts, lw, linestyle, col);
}

fn push_taylor_marker(
    sb: &mut SceneBuilder<'_>,
    plot_box: Rect,
    marker: MarkerShape,
    px: f64,
    py: f64,
    size: f64,
    fill: Color,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
) {
    if marker == MarkerShape::None || size <= 0.0 {
        return;
    }
    if sb.options.instanced_markers
        && let Some(shape_id) = marker_shape_id(marker)
    {
        let inst_start = sb.marker_instances.len() as u32;
        let explicit_ec = edgecolor
            .map(|c| color_to_arr(c, alpha))
            .filter(|arr| arr[3] > 0.0);
        let ec = explicit_ec
            .filter(|_| edgewidth.is_finite() && edgewidth > 0.0)
            .unwrap_or([0.0; 4]);
        let ew = if ec[3] > 0.0 { edgewidth as f32 } else { 0.0 };
        let raw_fill = color_to_arr(fill, alpha);
        let eff_fill = if marker.is_stroke_only()
            && let Some(ec_col) = explicit_ec
        {
            ec_col
        } else {
            raw_fill
        };
        sb.marker_instances.push(MarkerInstance {
            cx: px as f32,
            cy: py as f32,
            radius: (0.5 * size) as f32,
            shape_id,
            fill_color: eff_fill,
            edge_color: ec,
            edge_width: ew,
        });
        let inst_end = sb.marker_instances.len() as u32;
        sb.push_marker_instances(Some(plot_box), inst_start, inst_end);
    } else {
        sb.b2
            .push_marker(marker, px, py, size, fill, edgecolor, edgewidth, alpha);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_axes_taylor(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
    quadrant: u8,
    std_max: Option<f64>,
    ref_std: Option<f64>,
    show_rmsd: bool,
    corr_ticks: &[f64],
    theta_unit: Option<&str>,
    corr_label: Option<&str>,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let theme = sb.theme;
    let eff_smax = std_max
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| al.y_bounds.1.abs().max(1e-12));
    let mut tm = TaylorMapper::new(pb, al.y_bounds, quadrant);
    tm.smax = eff_smax;
    let theta_max = match quadrant {
        1 => FRAC_PI_2,
        2 => PI,
        3 => 1.5 * PI,
        _ => TAU,
    };
    let has_neg_x = quadrant >= 2;
    let arc_segs = if quadrant >= 3 { 128usize } else { 72usize };

    sb.begin_2d(Some(pb));
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    sb.b2.push_rect(
        pb.x,
        pb.y,
        pb.width,
        pb.height,
        color_to_arr(theme.figure_facecolor, 1.0),
    );

    // Fill Taylor sector / semicircle / circle background
    let center_v = sb.b2.push_vert(tm.cx, tm.cy, color_to_arr(bg, 1.0));
    let first_v = sb.b2.verts.len() as u32;
    for i in 0..=arc_segs {
        let ang = theta_max * (i as f64 / arc_segs as f64);
        let (sa, ca) = ang.sin_cos();
        sb.b2.push_vert(
            tm.cx + tm.outer_r * ca,
            tm.cy - tm.outer_r * sa,
            color_to_arr(bg, 1.0),
        );
    }
    for i in 0..arc_segs as u32 {
        sb.b2.push_tri(center_v, first_v + i, first_v + i + 1);
    }

    // 1. Concentric standard-deviation arcs (solid subtle grid)
    let raw_std_ticks = if !al.y_ticks.major.is_empty() {
        al.y_ticks.major.clone()
    } else {
        compute_ticks(
            0.0,
            tm.smax,
            &ScaleKind::Linear,
            if quadrant >= 2 { 3 } else { 5 },
        )
        .major
    };
    let std_ticks = if quadrant >= 2 && raw_std_ticks.len() > 4 {
        raw_std_ticks.into_iter().step_by(2).collect()
    } else {
        raw_std_ticks
    };
    let grid_col = color_to_arr(theme.grid_color, theme.grid_alpha.max(0.14));
    let grid_lw = theme.grid_linewidth.max(0.5);
    for t in &std_ticks {
        if t.value > 1e-12 && t.value < tm.smax * (1.0 - 1e-6) {
            let r_pt = (t.value / tm.smax) * tm.outer_r;
            push_taylor_arc(
                &mut sb.b2,
                tm.cx,
                tm.cy,
                r_pt,
                0.0,
                theta_max,
                arc_segs,
                grid_lw,
                LineStyle::Solid,
                grid_col,
            );
        }
    }

    // 2. Radial correlation spokes (`corr_ticks` if non-empty, else default POS_CORRS)
    const POS_CORRS: &[f64] = &[0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99];
    let spoke_col = color_to_arr(theme.grid_color, theme.grid_alpha.max(0.16));
    let tick_col = color_to_arr(theme.tick_color, 1.0);
    let tick_len = theme.tick_major_size;
    let tick_pad = theme.tick_major_pad;
    let unit_kind = theta_unit.map(|s| s.trim().to_ascii_lowercase());

    // Build `(theta_rad, corr_value, draw_label)` entries for the active quadrant(s).
    let mut spoke_entries: Vec<(f64, f64, bool)> = Vec::new();
    if !corr_ticks.is_empty() {
        for &raw_c in corr_ticks {
            if !raw_c.is_finite() || !(-1.0..=1.0).contains(&raw_c) {
                continue;
            }
            if quadrant == 1 && raw_c < -1e-9 {
                continue;
            }
            let theta = raw_c.clamp(-1.0, 1.0).acos();
            spoke_entries.push((theta, raw_c, true));
        }
    } else {
        for &c in POS_CORRS {
            spoke_entries.push((c.acos(), c, c > 0.0 || quadrant >= 2));
        }
        if quadrant >= 2 {
            for &c in POS_CORRS.iter().skip(1) {
                spoke_entries.push(((-c).acos(), -c, true));
            }
        }
        if quadrant == 3 {
            // Q3 lower-left quadrant: theta in (PI, 3*PI/2], negative correlations
            for &c in POS_CORRS.iter().skip(1) {
                let theta = TAU - (-c).acos();
                spoke_entries.push((theta, -c, true));
            }
        } else if quadrant == 4 {
            // Q4 lower half: theta in (PI, 2*PI)
            for &c in POS_CORRS.iter().skip(1) {
                spoke_entries.push((TAU - (-c).acos(), -c, true));
                spoke_entries.push((TAU - c.acos(), c, true));
            }
            spoke_entries.push((1.5 * PI, 0.0, true));
        }
    }

    let format_corr_tick = |theta: f64, c: f64| -> String {
        match unit_kind.as_deref() {
            Some("deg") => format!("{:.0}°", theta.to_degrees()),
            Some("rad") => format!("{theta:.2}"),
            _ => {
                if c.abs() < 1e-9 {
                    "0.0".to_string()
                } else if (c * 100.0 - (c * 100.0).round()).abs() < 1e-6
                    && (c * 10.0 - (c * 10.0).round()).abs() > 1e-6
                {
                    format!("{c:.2}")
                } else {
                    format!("{c:.1}")
                }
            }
        }
    };

    for &(theta, c, draw_label) in &spoke_entries {
        let (st, ct) = theta.sin_cos();
        let ex = tm.cx + tm.outer_r * ct;
        let ey = tm.cy - tm.outer_r * st;
        let on_spine = (theta).abs() < 1e-6
            || (quadrant == 1 && (theta - FRAC_PI_2).abs() < 1e-6)
            || (quadrant >= 2 && (theta - PI).abs() < 1e-6)
            || (quadrant == 3 && (theta - 1.5 * PI).abs() < 1e-6);
        if !on_spine {
            sb.b2.push_polyline(
                &[(tm.cx, tm.cy), (ex, ey)],
                grid_lw,
                LineStyle::Dotted,
                spoke_col,
            );
        }
        // Outer arc correlation tick mark
        let tx_out = tm.cx + (tm.outer_r + tick_len) * ct;
        let ty_out = tm.cy - (tm.outer_r + tick_len) * st;
        sb.b2
            .push_line_segment(ex, ey, tx_out, ty_out, theme.tick_major_width, tick_col);

        if draw_label {
            let lbl = format_corr_tick(theta, c);
            let (_, th) = estimate_text_size(&lbl, theme.tick_label_size, false);
            let r_lbl = tm.outer_r + tick_len + tick_pad + 2.0;
            let lx = tm.cx + r_lbl * ct;
            let mut ly = tm.cy - r_lbl * st;
            let align = if ct > 0.25 {
                TextAlign::Left
            } else if ct < -0.25 {
                TextAlign::Right
            } else {
                if st >= 0.0 {
                    ly -= 0.45 * th;
                } else {
                    ly += 0.45 * th;
                }
                TextAlign::Center
            };
            sb.labels.push(TextLabel {
                text: lbl,
                x_pt: lx,
                y_pt: ly,
                font_size_pt: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: theme.tick_color,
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

    // Optional correlation arc title (`corr_label`) — placed at 45° shoulder so it never collides with centered title
    if let Some(lbl) = corr_label.map(str::trim).filter(|s| !s.is_empty()) {
        let ang = 0.25 * PI;
        let (sa, ca) = ang.sin_cos();
        let r_lbl = tm.outer_r + tick_len + tick_pad + theme.tick_label_size + 11.0;
        sb.labels.push(TextLabel {
            text: lbl.to_string(),
            x_pt: tm.cx + r_lbl * ca,
            y_pt: tm.cy - r_lbl * sa,
            font_size_pt: theme.label_size,
            weight: FontWeight::Normal,
            color: theme.label_color,
            align: TextAlign::Center,
            rotation_deg: 45.0,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
        });
    }

    // 3. Green/teal dashed concentric RMSD arcs centered at (ref_std, 0.0)
    if show_rmsd
        && let Some(r_ref) = ref_std
        && r_ref.is_finite()
        && r_ref > 0.0
    {
        let rmsd_color = Color::from_hex("#2a7b76").unwrap_or(Color::from_rgba8(42, 123, 118, 255));
        let rmsd_col_arr = color_to_arr(rmsd_color, 0.85);
        let rmsd_ticks = compute_ticks(0.0, tm.smax * 1.25, &ScaleKind::Linear, 5);
        let mut run = Vec::with_capacity(96);
        let rmsd_angle_max = if quadrant >= 3 { TAU } else { PI };
        let segs = if quadrant >= 3 { 180usize } else { 120usize };
        for rt in &rmsd_ticks.major {
            let d = rt.value;
            if !d.is_finite() || d <= 1e-12 || d > tm.smax + r_ref {
                continue;
            }
            run.clear();
            let mut label_candidate: Option<(f64, f64)> = None;
            for i in 0..=segs {
                let a = rmsd_angle_max * (i as f64 / segs as f64);
                let x0 = r_ref + d * a.cos();
                let y0 = d * a.sin();
                let next_i = (i + 1).min(segs);
                let a1 = rmsd_angle_max * (next_i as f64 / segs as f64);
                let x1 = r_ref + d * a1.cos();
                let y1 = d * a1.sin();
                if i < segs {
                    let (clipped_segs, count) =
                        clip_segment_to_taylor_multi((x0, y0), (x1, y1), tm.smax, quadrant);
                    if let Some((c0, c1)) = clipped_segs.into_iter().take(count).flatten().next() {
                        if let (Some(p0), Some(p1)) = (tm.map_xy(c0.0, c0.1), tm.map_xy(c1.0, c1.1))
                        {
                            if run.is_empty() {
                                run.push(p0);
                            } else if let Some(&last) = run.last()
                                && (last.0 - p0.0).hypot(last.1 - p0.1) > 1e-2
                            {
                                if run.len() >= 2 {
                                    sb.b2.push_polyline(
                                        &run,
                                        0.85,
                                        LineStyle::Dashed,
                                        rmsd_col_arr,
                                    );
                                }
                                run.clear();
                                run.push(p0);
                            }
                            run.push(p1);
                            if label_candidate.is_none() && (a - 1.1).abs() < 0.35 {
                                label_candidate = Some(p0);
                            }
                        }
                    } else if run.len() >= 2 {
                        sb.b2
                            .push_polyline(&run, 0.85, LineStyle::Dashed, rmsd_col_arr);
                        run.clear();
                    } else {
                        run.clear();
                    }
                }
            }
            if run.len() >= 2 {
                sb.b2
                    .push_polyline(&run, 0.85, LineStyle::Dashed, rmsd_col_arr);
            }
            if let Some((lx, ly)) = label_candidate {
                sb.labels.push(TextLabel {
                    text: rt.label.clone(),
                    x_pt: lx,
                    y_pt: ly - 3.0,
                    font_size_pt: theme.tick_label_size * 0.88,
                    weight: FontWeight::Normal,
                    color: rmsd_color,
                    align: TextAlign::Center,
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

    // 4. Data series (Line / Scatter / ErrorBar) clipped strictly to the Taylor arc,
    // interleaved stably with explicit-zorder patches via a matching Cartesian DataMapper2D.
    let taylor_mapper = DataMapper2D {
        plot_box: Rect::new(
            tm.cx - tm.outer_r,
            tm.cy - tm.outer_r,
            2.0 * tm.outer_r,
            2.0 * tm.outer_r,
        ),
        x_bounds: (-tm.smax, tm.smax),
        y_bounds: (-tm.smax, tm.smax),
        xscale: &ScaleKind::Linear,
        yscale: &ScaleKind::Linear,
        invert_x: false,
        invert_y: false,
    };
    if !ax.patches.is_empty() {
        tessellate_reference_patches_2d(sb, &ax.patches, &taylor_mapper, ax.config.hatch);
    }
    let mut items: Vec<(i32, u8, usize)> = Vec::with_capacity(ax.series.len() + ax.patches.len());
    for (i, s) in ax.series.iter().enumerate() {
        items.push((series_zorder(s), 1, i));
    }
    for (j, p) in ax.patches.iter().enumerate() {
        if let Some(z) = p.zorder() {
            let kind = if p.is_reference() { 0 } else { 3 };
            items.push((z, kind, j));
        }
    }
    items.sort_by_key(|&(z, kind, _)| (z, kind));
    let norm = &ax.config.color_norm;

    for (_, kind, idx) in items {
        if kind != 1 {
            tessellate_patches_2d(
                sb,
                std::slice::from_ref(&ax.patches[idx]),
                &taylor_mapper,
                ax.config.hatch,
            );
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
                let lcol = color_to_arr(*color, *alpha);
                if *linestyle != LineStyle::None && *linewidth > 0.0 && lcol[3] > 0.0 && n >= 2 {
                    let mut run: Vec<(f64, f64)> = Vec::new();
                    for i in 0..(n - 1) {
                        let (clipped_segs, count) = clip_segment_to_taylor_multi(
                            (x[i], y[i]),
                            (x[i + 1], y[i + 1]),
                            tm.smax,
                            quadrant,
                        );
                        let mut any_hit = false;
                        for (c0, c1) in clipped_segs.into_iter().take(count).flatten() {
                            if let (Some(p0), Some(p1)) =
                                (tm.map_xy(c0.0, c0.1), tm.map_xy(c1.0, c1.1))
                            {
                                any_hit = true;
                                if run.is_empty() {
                                    run.push(p0);
                                } else if let Some(&last) = run.last()
                                    && (last.0 - p0.0).hypot(last.1 - p0.1) > 1e-3
                                {
                                    if run.len() >= 2 {
                                        sb.b2.push_polyline(&run, *linewidth, *linestyle, lcol);
                                    }
                                    run.clear();
                                    run.push(p0);
                                }
                                run.push(p1);
                            }
                        }
                        if !any_hit {
                            if run.len() >= 2 {
                                sb.b2.push_polyline(&run, *linewidth, *linestyle, lcol);
                            }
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
                    for i in 0..n {
                        if tm.contains_data(x[i], y[i])
                            && let Some((px, py)) = tm.map_xy(x[i], y[i])
                        {
                            push_taylor_marker(
                                sb,
                                pb,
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
                for i in 0..n {
                    if !tm.contains_data(x[i], y[i]) {
                        continue;
                    }
                    let Some((px, py)) = tm.map_xy(x[i], y[i]) else {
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
                    push_taylor_marker(
                        sb,
                        pb,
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
                let n = x.len().min(y.len());
                let col = color_to_arr(*color, *alpha);
                let lw = linewidth.max(0.8);
                if *linewidth > 0.0 && col[3] > 0.0 && n >= 2 {
                    let mut run: Vec<(f64, f64)> = Vec::new();
                    for i in 0..(n - 1) {
                        if let Some((c0, c1)) = clip_segment_to_taylor(
                            (x[i], y[i]),
                            (x[i + 1], y[i + 1]),
                            tm.smax,
                            quadrant,
                        ) && let (Some(p0), Some(p1)) =
                            (tm.map_xy(c0.0, c0.1), tm.map_xy(c1.0, c1.1))
                        {
                            if run.is_empty() {
                                run.push(p0);
                            }
                            run.push(p1);
                        } else if run.len() >= 2 {
                            sb.b2.push_solid_polyline(&run, *linewidth, col);
                            run.clear();
                        } else {
                            run.clear();
                        }
                    }
                    if run.len() >= 2 {
                        sb.b2.push_solid_polyline(&run, *linewidth, col);
                    }
                }
                for i in 0..n {
                    if let Some(xe) = xerr
                        && let Some(&err) = xe.get(i)
                        && err.is_finite()
                        && err >= 0.0
                        && let Some((c0, c1)) = clip_segment_to_taylor(
                            (x[i] - err, y[i]),
                            (x[i] + err, y[i]),
                            tm.smax,
                            quadrant,
                        )
                        && let (Some(p0), Some(p1)) = (tm.map_xy(c0.0, c0.1), tm.map_xy(c1.0, c1.1))
                    {
                        sb.b2.push_line_segment(p0.0, p0.1, p1.0, p1.1, lw, col);
                        if *capsize > 0.0 {
                            sb.b2.push_line_segment(
                                p0.0,
                                p0.1 - capsize,
                                p0.0,
                                p0.1 + capsize,
                                lw,
                                col,
                            );
                            sb.b2.push_line_segment(
                                p1.0,
                                p1.1 - capsize,
                                p1.0,
                                p1.1 + capsize,
                                lw,
                                col,
                            );
                        }
                    }
                    if let Some(ye) = yerr
                        && let Some(&err) = ye.get(i)
                        && err.is_finite()
                        && err >= 0.0
                        && let Some((c0, c1)) = clip_segment_to_taylor(
                            (x[i], y[i] - err),
                            (x[i], y[i] + err),
                            tm.smax,
                            quadrant,
                        )
                        && let (Some(p0), Some(p1)) = (tm.map_xy(c0.0, c0.1), tm.map_xy(c1.0, c1.1))
                    {
                        sb.b2.push_line_segment(p0.0, p0.1, p1.0, p1.1, lw, col);
                        if *capsize > 0.0 {
                            sb.b2.push_line_segment(
                                p0.0 - capsize,
                                p0.1,
                                p0.0 + capsize,
                                p0.1,
                                lw,
                                col,
                            );
                            sb.b2.push_line_segment(
                                p1.0 - capsize,
                                p1.1,
                                p1.0 + capsize,
                                p1.1,
                                lw,
                                col,
                            );
                        }
                    }
                    if *marker != MarkerShape::None
                        && *markersize > 0.0
                        && tm.contains_data(x[i], y[i])
                        && let Some((px, py)) = tm.map_xy(x[i], y[i])
                    {
                        push_taylor_marker(
                            sb,
                            pb,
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
            _ => {}
        }
    }

    if !ax.patches.is_empty() {
        tessellate_shape_patches_2d(sb, &ax.patches, &taylor_mapper, ax.config.hatch);
    }

    // Reference standard deviation star/marker at (ref_std, 0.0)
    if let Some(r_ref) = ref_std
        && r_ref.is_finite()
        && r_ref > 0.0
        && r_ref <= tm.smax * (1.0 + 1e-6)
        && let Some((rx, ry)) = tm.map_xy(r_ref, 0.0)
    {
        let ref_col = Color::from_hex("#2a7b76").unwrap_or(theme.axes_edgecolor);
        push_taylor_marker(
            sb,
            pb,
            MarkerShape::Star,
            rx,
            ry,
            theme.marker_size * 1.5,
            ref_col,
            Some(theme.axes_edgecolor),
            0.5,
            1.0,
        );
    }

    // 5. Outer arc border + straight spines + bottom/left standard-deviation tick marks & labels
    sb.begin_2d(None);
    let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
    let edge_lw = theme.axes_linewidth;
    push_taylor_arc(
        &mut sb.b2,
        tm.cx,
        tm.cy,
        tm.outer_r,
        0.0,
        theta_max,
        arc_segs.max(96),
        edge_lw,
        LineStyle::Solid,
        edge_col,
    );
    let left_x = if has_neg_x { tm.cx - tm.outer_r } else { tm.cx };
    sb.b2.push_line_segment(
        left_x - 0.5 * edge_lw,
        tm.cy,
        tm.cx + tm.outer_r + 0.5 * edge_lw,
        tm.cy,
        edge_lw,
        edge_col,
    );
    match quadrant {
        1 => {
            sb.b2.push_line_segment(
                tm.cx,
                tm.cy + 0.5 * edge_lw,
                tm.cx,
                tm.cy - tm.outer_r - 0.5 * edge_lw,
                edge_lw,
                edge_col,
            );
        }
        3 => {
            sb.b2.push_line_segment(
                tm.cx,
                tm.cy - tm.outer_r - 0.5 * edge_lw,
                tm.cx,
                tm.cy + tm.outer_r + 0.5 * edge_lw,
                edge_lw,
                edge_col,
            );
        }
        4 => {
            sb.b2.push_line_segment(
                tm.cx,
                tm.cy - tm.outer_r - 0.5 * edge_lw,
                tm.cx,
                tm.cy + tm.outer_r + 0.5 * edge_lw,
                edge_lw,
                edge_col,
            );
        }
        _ => {}
    }

    for t in &std_ticks {
        if !t.value.is_finite() || t.value < -1e-9 || t.value > tm.smax * (1.0 + 1e-6) {
            continue;
        }
        let r_pt = (t.value / tm.smax) * tm.outer_r;
        let (_, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
        // Bottom positive tick
        let bx = tm.cx + r_pt;
        sb.b2.push_line_segment(
            bx,
            tm.cy,
            bx,
            tm.cy + tick_len,
            theme.tick_major_width,
            tick_col,
        );
        sb.labels.push(TextLabel {
            text: t.label.clone(),
            x_pt: bx,
            y_pt: tm.cy + tick_len + tick_pad + 0.5 * th,
            font_size_pt: theme.tick_label_size,
            weight: FontWeight::Normal,
            color: theme.tick_color,
            align: TextAlign::Center,
            rotation_deg: 0.0,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
        });

        if has_neg_x && t.value > 1e-12 {
            // Bottom negative mirror tick
            let nx = tm.cx - r_pt;
            sb.b2.push_line_segment(
                nx,
                tm.cy,
                nx,
                tm.cy + tick_len,
                theme.tick_major_width,
                tick_col,
            );
            sb.labels.push(TextLabel {
                text: format!("-{}", t.label),
                x_pt: nx,
                y_pt: tm.cy + tick_len + tick_pad + 0.5 * th,
                font_size_pt: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: theme.tick_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
            });
        } else if quadrant == 1 && t.value > 1e-12 {
            // Left vertical spine tick for quadrant == 1
            let ly = tm.cy - r_pt;
            sb.b2.push_line_segment(
                tm.cx - tick_len,
                ly,
                tm.cx,
                ly,
                theme.tick_major_width,
                tick_col,
            );
            sb.labels.push(TextLabel {
                text: t.label.clone(),
                x_pt: tm.cx - tick_len - tick_pad,
                y_pt: ly,
                font_size_pt: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: theme.tick_color,
                align: TextAlign::Right,
                rotation_deg: 0.0,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
            });
        }
    }

    sb.flush_2d();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_geo::world_coastlines;

    fn poly_signed_area_2d(ring: &[[f64; 2]]) -> f64 {
        let mut area = 0.0;
        for w in ring.windows(2) {
            area += w[0][0] * w[1][1] - w[1][0] * w[0][1];
        }
        if let (Some(first), Some(last)) = (ring.first(), ring.last()) {
            area += last[0] * first[1] - first[0] * last[1];
        }
        0.5 * area
    }

    #[test]
    fn orthographic_clip_polygon_closes_along_short_limb_without_slivers() {
        let coastlines = world_coastlines();
        for &clat in &[-60.0, -30.0, 0.0, 15.0, 25.0, 28.0, 45.0, 70.0] {
            for clon in (-180..=165).step_by(15) {
                let clon = clon as f64;
                let basis = OrthoBasis::new(clon, clat).unwrap();
                for (p_idx, poly) in coastlines.iter().enumerate() {
                    let max_poly_lat = poly
                        .iter()
                        .map(|&(_, lat)| lat)
                        .fold(f64::NEG_INFINITY, f64::max);
                    let clipped = orthographic_clip_polygon(poly, clon, clat);
                    for ring in &clipped.fills {
                        let area = poly_signed_area_2d(ring).abs();
                        assert!(
                            area < 0.65 * std::f64::consts::PI,
                            "polygon {p_idx} at ({clon}, {clat}) produced oversized clipped ring area {area:.3}"
                        );
                        if max_poly_lat < 84.5 {
                            for &[x, y] in ring {
                                let zc = (1.0 - x * x - y * y).max(0.0).sqrt();
                                let p3z =
                                    x * basis.east[2] + y * basis.north[2] + zc * basis.view_dir[2];
                                let pt_lat = p3z.clamp(-1.0, 1.0).asin().to_degrees();
                                assert!(
                                    pt_lat <= 85.0,
                                    "polygon {p_idx} (max_lat={max_poly_lat:.2}) at ({clon}, {clat}) bridged near north pole (lat={pt_lat:.2})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
