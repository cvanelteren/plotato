//! Polar projection patch tessellation for WGPU (`Polygon`, `HLine`, `VLine`, `HSpan`, `VSpan`, `Rect`, `Circle`, `Arrow`).

use plotato_core::PatchSpec;
use plotato_core::polar_marks::PolarFrame;
use plotato_style::{Color, FontWeight, LineStyle, TextAlign, Theme};

use crate::tessellate::{SceneBuilder, color_to_arr};
use crate::text::TextLabel;

use super::cartesian::{
    push_arrow_2d, push_circle_fill, push_circle_outline, push_polygon_ear_clip,
};

/// Clip a 2D polygon against a directed half-plane `(nx, ny) · (p - o) >= 0`.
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

/// Clip a polygon to the polar outer disc (and radial sector edges when sweep <= 180 deg).
fn clip_poly_to_polar_frame(pts: &[(f64, f64)], frame: &PolarFrame) -> Vec<(f64, f64)> {
    if pts.len() < 3 || !frame.radius.is_finite() || frame.radius <= 0.0 {
        return Vec::new();
    }
    let r = frame.radius;
    let r2 = (r + 1e-4) * (r + 1e-4);
    let all_in_disc = pts.iter().all(|&(x, y)| {
        let dx = x - frame.cx;
        let dy = y - frame.cy;
        dx * dx + dy * dy <= r2
    });
    let mut poly = pts.to_vec();
    if !all_in_disc {
        // Clip against a 96-sided convex regular polygon inscribed in the outer disc.
        let n_sides = 96usize;
        for k in 0..n_sides {
            let ang = std::f64::consts::TAU * (k as f64) / (n_sides as f64);
            let (sa, ca) = ang.sin_cos();
            // Point on boundary (cx + r*cos, cy - r*sin), inward normal (-cos, +sin).
            poly = clip_poly_half_plane(&poly, frame.cx + r * ca, frame.cy - r * sa, -ca, sa);
            if poly.len() < 3 {
                return Vec::new();
            }
        }
    }
    if !frame.is_full_circle
        && let Some((sa, sb)) = frame.sector_screen
    {
        let sweep = (sb - sa).abs();
        if sweep > 1e-6 && sweep <= std::f64::consts::PI + 1e-6 {
            let (s0, c0) = sa.sin_cos();
            let (s1, c1) = sb.sin_cos();
            // Screen-space ray for angle `a` is `(cos a, -sin a)`; CCW inward normal from `sa` is
            // `(-sin a, -cos a)` and CW inward normal from `sb` is `(sin b, cos b)`.
            poly = clip_poly_half_plane(&poly, frame.cx, frame.cy, -s0, -c0);
            poly = clip_poly_half_plane(&poly, frame.cx, frame.cy, s1, c1);
        }
    }
    poly
}

/// Clip a line segment `(a, b)` to the circular disc `(cx, cy, r)`.
fn clip_segment_to_disc(
    a: (f64, f64),
    b: (f64, f64),
    cx: f64,
    cy: f64,
    r: f64,
) -> Option<((f64, f64), (f64, f64))> {
    let ax = a.0 - cx;
    let ay = a.1 - cy;
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let qa = dx * dx + dy * dy;
    let qc = ax * ax + ay * ay - r * r;
    if qa <= 1e-18 {
        return (qc <= 0.0).then_some((a, b));
    }
    let qb = 2.0 * (ax * dx + ay * dy);
    let disc = qb * qb - 4.0 * qa * qc;
    if disc < 0.0 {
        return None;
    }
    let sqrt_d = disc.sqrt();
    let t0 = ((-qb - sqrt_d) / (2.0 * qa)).max(0.0);
    let t1 = ((-qb + sqrt_d) / (2.0 * qa)).min(1.0);
    if t1 <= t0 {
        return None;
    }
    Some((
        (a.0 + dx * t0, a.1 + dy * t0),
        (a.0 + dx * t1, a.1 + dy * t1),
    ))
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
    if pts.len() < 3 {
        return;
    }
    let clipped = clip_poly_to_polar_frame(pts, frame);
    let fill_col = color_to_arr(facecolor, alpha);
    if fill_col[3] > 0.0 && clipped.len() >= 3 {
        push_polygon_ear_clip(&mut sb.b2, &clipped, fill_col);
    }
    if let Some(ec) = edgecolor
        && edgewidth > 0.0
    {
        let ec_arr = color_to_arr(ec, alpha);
        if ec_arr[3] > 0.0 {
            let n = pts.len();
            for i in 0..n {
                let p0 = pts[i];
                let p1 = pts[(i + 1) % n];
                if let Some((c0, c1)) =
                    clip_segment_to_disc(p0, p1, frame.cx, frame.cy, frame.radius)
                {
                    sb.b2
                        .push_line_segment(c0.0, c0.1, c1.0, c1.1, edgewidth, ec_arr);
                }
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
