//! Polar projection patch tessellation for WGPU (`Polygon`, `HLine`, `VLine`, `HSpan`, `VSpan`, `Rect`, `Circle`, `Arrow`).

use plotato_core::PatchSpec;
use plotato_core::polar_marks::PolarFrame;
use plotato_style::{Color, FontWeight, LineStyle, TextAlign, Theme};

use crate::tessellate::{SceneBuilder, color_to_arr};
use crate::text::TextLabel;

use super::cartesian::{
    push_arrow_2d, push_circle_fill, push_circle_outline, push_polygon_ear_clip,
};

/// Clip a 2D polygon against a directed half-plane `dot((nx, ny), p - o) >= 0`.
fn clip_poly_half_plane(
    input: &[(f64, f64)],
    ox: f64,
    oy: f64,
    nx: f64,
    ny: f64,
) -> Vec<(f64, f64)> {
    if input.len() < 3 {
        return Vec::new();
    }
    let signed = |p: (f64, f64)| (p.0 - ox) * nx + (p.1 - oy) * ny;
    let mut out = Vec::with_capacity(input.len() + 2);
    let Some(&mut_prev) = input.last() else {
        return out;
    };
    let mut prev = mut_prev;
    let mut prev_d = signed(prev);
    for &cur in input {
        let cur_d = signed(cur);
        if cur_d >= 0.0 {
            if prev_d < 0.0 {
                let denom = prev_d - cur_d;
                let t = if denom.abs() > 1e-12 {
                    (prev_d / denom).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                out.push((prev.0 + (cur.0 - prev.0) * t, prev.1 + (cur.1 - prev.1) * t));
            }
            out.push(cur);
        } else if prev_d >= 0.0 {
            let denom = prev_d - cur_d;
            let t = if denom.abs() > 1e-12 {
                (prev_d / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            out.push((prev.0 + (cur.0 - prev.0) * t, prev.1 + (cur.1 - prev.1) * t));
        }
        prev = cur;
        prev_d = cur_d;
    }
    out
}

/// Angular slice half-planes describing one convex wedge of a polar disc / sector / annulus.
fn polar_wedge_slices(frame: &PolarFrame) -> Vec<(f64, f64)> {
    let (a0, a1) = if !frame.is_full_circle
        && let Some((sa, sb)) = frame.sector_screen
    {
        (sa, sb)
    } else {
        (0.0, std::f64::consts::TAU)
    };
    let sweep = (a1 - a0).abs();
    if sweep <= 1e-9 {
        return Vec::new();
    }
    // Use <= 2 deg convex wedges with inscribed outer chords so zero pixels can ever exceed
    // `frame.radius` at any DPI while keeping chord sagitta < 0.15 px even at 576 dpi.
    let n_slices = (sweep / (2.0_f64.to_radians())).ceil().clamp(1.0, 360.0) as usize;
    let step = (a1 - a0) / (n_slices as f64);
    (0..n_slices)
        .map(|k| (a0 + step * (k as f64), a0 + step * ((k + 1) as f64)))
        .collect()
}

/// Clip a 2D polygon to one convex annular wedge `[ang0, ang1]` in `[r_inner, r_outer]`.
fn clip_poly_to_wedge(
    pts: &[(f64, f64)],
    frame: &PolarFrame,
    ang0: f64,
    ang1: f64,
) -> Vec<(f64, f64)> {
    let (s0, c0) = ang0.sin_cos();
    let (s1, c1) = ang1.sin_cos();
    let mut poly = clip_poly_half_plane(pts, frame.cx, frame.cy, -s0, -c0);
    if poly.len() < 3 {
        return Vec::new();
    }
    poly = clip_poly_half_plane(&poly, frame.cx, frame.cy, s1, c1);
    if poly.len() < 3 {
        return Vec::new();
    }
    let am = 0.5 * (ang0 + ang1);
    let half_d = 0.5 * (ang1 - ang0).abs();
    let (sm, cm) = am.sin_cos();
    // Inscribed chord at `r_out * cos(half_d)` guarantees every clipped vertex stays <= `r_out`.
    let r_chord = frame.radius * half_d.cos();
    poly = clip_poly_half_plane(
        &poly,
        frame.cx + r_chord * cm,
        frame.cy - r_chord * sm,
        -cm,
        sm,
    );
    if poly.len() < 3 {
        return Vec::new();
    }
    if frame.inner_r > 1e-6 {
        // Tangent plane at `r_in` guarantees every clipped vertex stays >= `r_in`.
        let r_in = frame.inner_r;
        poly = clip_poly_half_plane(&poly, frame.cx + r_in * cm, frame.cy - r_in * sm, cm, -sm);
    }
    poly
}

/// Push an expanded stroke quad (and optional join cap) clipped strictly to the polar frame wedges.
fn push_clipped_stroke_quad(
    sb: &mut SceneBuilder<'_>,
    frame: &PolarFrame,
    slices: &[(f64, f64)],
    p0: (f64, f64),
    p1: (f64, f64),
    half_w: f64,
    col: [f32; 4],
) {
    let dx = p1.0 - p0.0;
    let dy = p1.1 - p0.1;
    let len = dx.hypot(dy);
    if len <= 1e-9 || half_w <= 0.0 {
        return;
    }
    let nx = -dy / len * half_w;
    let ny = dx / len * half_w;
    let quad = [
        (p0.0 + nx, p0.1 + ny),
        (p1.0 + nx, p1.1 + ny),
        (p1.0 - nx, p1.1 - ny),
        (p0.0 - nx, p0.1 - ny),
    ];
    for &(ang0, ang1) in slices {
        let clipped = clip_poly_to_wedge(&quad, frame, ang0, ang1);
        if clipped.len() >= 3 {
            push_polygon_ear_clip(&mut sb.b2, &clipped, col);
        }
    }
}

fn fill_stroke_polar_poly(
    sb: &mut SceneBuilder<'_>,
    frame: &PolarFrame,
    pts: &[(f64, f64)],
    facecolor: Color,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
) {
    if pts.len() < 3 || !frame.radius.is_finite() || frame.radius <= 0.0 {
        return;
    }
    let fill_col = color_to_arr(facecolor, alpha);
    let ec_arr = edgecolor
        .filter(|_| edgewidth > 0.0)
        .map(|ec| color_to_arr(ec, alpha))
        .filter(|arr| arr[3] > 0.0);

    let max_r = pts
        .iter()
        .map(|&(x, y)| (x - frame.cx).hypot(y - frame.cy))
        .fold(0.0_f64, f64::max);
    let fill_in_disc = frame.is_full_circle && frame.inner_r <= 1e-6 && max_r <= frame.radius;
    let half_w = 0.5 * edgewidth;
    let stroke_strictly_in_disc =
        frame.is_full_circle && frame.inner_r <= 1e-6 && max_r + half_w + 0.25 <= frame.radius;

    let need_slices =
        (fill_col[3] > 0.0 && !fill_in_disc) || (ec_arr.is_some() && !stroke_strictly_in_disc);
    let slices = if need_slices {
        polar_wedge_slices(frame)
    } else {
        Vec::new()
    };

    if fill_col[3] > 0.0 {
        if fill_in_disc {
            push_polygon_ear_clip(&mut sb.b2, pts, fill_col);
        } else {
            for &(ang0, ang1) in &slices {
                let clipped = clip_poly_to_wedge(pts, frame, ang0, ang1);
                if clipped.len() >= 3 {
                    push_polygon_ear_clip(&mut sb.b2, &clipped, fill_col);
                }
            }
        }
    }
    if let Some(arr) = ec_arr {
        let n = pts.len();
        if stroke_strictly_in_disc {
            for i in 0..n {
                let p0 = pts[i];
                let p1 = pts[(i + 1) % n];
                sb.b2
                    .push_line_segment(p0.0, p0.1, p1.0, p1.1, edgewidth, arr);
            }
        } else {
            for i in 0..n {
                let p0 = pts[i];
                let p1 = pts[(i + 1) % n];
                push_clipped_stroke_quad(sb, frame, &slices, p0, p1, half_w, arr);
            }
        }
    }
}

pub(super) fn tessellate_polar_patches(
    sb: &mut SceneBuilder<'_>,
    patches: &[PatchSpec],
    frame: &PolarFrame,
    theme: &Theme,
) {
    let (cx, cy, r_outer, r_inner) = (frame.cx, frame.cy, frame.radius, frame.inner_r);
    for patch in patches {
        match patch {
            PatchSpec::Polygon {
                points,
                facecolor,
                edgecolor,
                edgewidth,
                alpha,
                ..
            } => {
                let pts: Vec<(f64, f64)> = points
                    .iter()
                    .filter_map(|p| frame.map_point(p[0], p[1]))
                    .collect();
                fill_stroke_polar_poly(sb, frame, &pts, *facecolor, *edgecolor, *edgewidth, *alpha);
            }
            PatchSpec::HLine {
                y,
                color,
                linewidth,
                linestyle,
                alpha,
                ..
            } => {
                if let Some(frac) = frame.r_frac(*y)
                    && frac > 0.0
                    && *linestyle != LineStyle::None
                    && *linewidth > 0.0
                {
                    let pts = frame.sample_arc_pts(frac * r_outer, 96);
                    let col = color_to_arr(*color, *alpha);
                    if col[3] > 0.0 && pts.len() >= 2 {
                        sb.b2.push_polyline(&pts, *linewidth, *linestyle, col);
                    }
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
                if *linestyle != LineStyle::None && *linewidth > 0.0 {
                    let r_start = r_inner + ymin_frac * (r_outer - r_inner);
                    let r_end = r_inner + ymax_frac * (r_outer - r_inner);
                    let a = frame.screen_angle(*x);
                    let col = color_to_arr(*color, *alpha);
                    if col[3] > 0.0 {
                        let p0 = (cx + r_start * a.cos(), cy - r_start * a.sin());
                        let p1 = (cx + r_end * a.cos(), cy - r_end * a.sin());
                        sb.b2.push_polyline(&[p0, p1], *linewidth, *linestyle, col);
                    }
                }
            }
            PatchSpec::HSpan {
                ymin,
                ymax,
                color,
                alpha,
                edgecolor,
                ..
            } => {
                let r_a = frame.r_frac(*ymin).unwrap_or(0.0) * r_outer;
                let r_b = frame.r_frac(*ymax).unwrap_or(0.0) * r_outer;
                let mut poly = frame.sample_arc_pts(r_a.max(r_b), 96);
                poly.extend(frame.sample_arc_pts(r_a.min(r_b), 96).into_iter().rev());
                fill_stroke_polar_poly(
                    sb,
                    frame,
                    &poly,
                    *color,
                    *edgecolor,
                    theme.patch_linewidth,
                    *alpha,
                );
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
                let r_start = r_inner + ymin_frac * (r_outer - r_inner);
                let r_end = r_inner + ymax_frac * (r_outer - r_inner);
                let mut poly = Vec::with_capacity(50);
                for k in 0..=24 {
                    let a = frame.screen_angle(xmin + (xmax - xmin) * (k as f64 / 24.0));
                    poly.push((cx + r_end * a.cos(), cy - r_end * a.sin()));
                }
                for k in (0..=24).rev() {
                    let a = frame.screen_angle(xmin + (xmax - xmin) * (k as f64 / 24.0));
                    poly.push((cx + r_start * a.cos(), cy - r_start * a.sin()));
                }
                fill_stroke_polar_poly(
                    sb,
                    frame,
                    &poly,
                    *color,
                    *edgecolor,
                    theme.patch_linewidth,
                    *alpha,
                );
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
                ..
            } => {
                let corners = [
                    [*x, *y],
                    [*x + *width, *y],
                    [*x + *width, *y + *height],
                    [*x, *y + *height],
                ];
                let pts: Vec<(f64, f64)> = corners
                    .iter()
                    .filter_map(|p| frame.map_point(p[0], p[1]))
                    .collect();
                fill_stroke_polar_poly(sb, frame, &pts, *facecolor, *edgecolor, *edgewidth, *alpha);
            }
            PatchSpec::Circle {
                cx: pcx,
                cy: pcy,
                radius,
                facecolor,
                edgecolor,
                edgewidth,
                alpha,
                ..
            } => {
                if let Some((px, py)) = frame.map_point(*pcx, *pcy) {
                    let rad = (radius / (frame.r_max - frame.r_origin).abs().max(1e-12)) * r_outer;
                    let fc = color_to_arr(*facecolor, *alpha);
                    if fc[3] > 0.0 {
                        push_circle_fill(&mut sb.b2, px, py, rad, 48, fc);
                    }
                    if let Some(ec) = edgecolor
                        && *edgewidth > 0.0
                    {
                        let ec_arr = color_to_arr(*ec, *alpha);
                        if ec_arr[3] > 0.0 {
                            push_circle_outline(&mut sb.b2, px, py, rad, 48, *edgewidth, ec_arr);
                        }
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
                ..
            } => {
                if let (Some(p_tail), Some(p_tip)) = (
                    frame.map_point(xytext[0], xytext[1]),
                    frame.map_point(*x, *y),
                ) {
                    let col = color_to_arr(*color, 1.0);
                    push_arrow_2d(
                        &mut sb.b2,
                        [p_tail.0, p_tail.1],
                        [p_tip.0, p_tip.1],
                        *linewidth,
                        (*head_length, *head_width),
                        col,
                    );
                    if let Some(txt) = text.as_deref().filter(|s| !s.is_empty()) {
                        sb.labels.push(TextLabel {
                            text: txt.to_string(),
                            x_pt: p_tail.0,
                            y_pt: p_tail.1,
                            font_size_pt: font_size.unwrap_or(theme.font_size),
                            weight: FontWeight::Normal,
                            italic: false,
                            color: *color,
                            align: TextAlign::Center,
                            rotation_deg: 0.0,
                            border_color: None,
                            border_width_pt: 0.0,
                            bbox: None,
                            linespacing: None,
                            font_family: None,
                        });
                    }
                }
            }
        }
    }
}
