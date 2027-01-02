//! Hatch pattern clipping onto rectangles and polygons for GPU tessellation.

use plotato_style::{Color, HatchPattern, Theme};

use crate::tessellate::{MeshBuilder2D, color_to_arr};
use crate::tessellate_v2::push_circle_fill;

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
fn push_clipped_rect_line(
    b2: &mut MeshBuilder2D,
    rect: [f64; 4],
    normal: [f64; 2],
    c: f64,
    lw: f64,
    col: [f32; 4],
) {
    let [x0, y0, x1, y1] = rect;
    let [nx, ny] = normal;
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

    let counts = hatch.counts();
    let max_d = counts.max_density().max(1) as f64;
    let lw = if max_d <= 1.0 {
        HATCH_LW_PT
    } else {
        (HATCH_LW_PT / max_d.powf(0.30)).clamp(0.35, HATCH_LW_PT)
    };

    let emit_horizontal = |b2: &mut MeshBuilder2D, step: f64| {
        let k0 = (y0 / step).ceil() as i64;
        let k1 = (y1 / step).floor() as i64;
        for k in k0..=k1 {
            let y = k as f64 * step;
            if y >= y0 && y <= y1 {
                b2.push_line_segment(x0, y, x1, y, lw, col);
            }
        }
    };

    let emit_vertical = |b2: &mut MeshBuilder2D, step: f64| {
        let k0 = (x0 / step).ceil() as i64;
        let k1 = (x1 / step).floor() as i64;
        for k in k0..=k1 {
            let x = k as f64 * step;
            if x >= x0 && x <= x1 {
                b2.push_line_segment(x, y0, x, y1, lw, col);
            }
        }
    };

    // `/` in canvas coords (+x right, +y down): x + y = const -> unit normal (1/sqrt2, 1/sqrt2)
    let emit_slash = |b2: &mut MeshBuilder2D, step: f64| {
        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
        let c_min = (x0 + y0) * inv_s2;
        let c_max = (x1 + y1) * inv_s2;
        let k0 = (c_min / step).ceil() as i64;
        let k1 = (c_max / step).floor() as i64;
        for k in k0..=k1 {
            let c = k as f64 * step;
            push_clipped_rect_line(b2, [x0, y0, x1, y1], [inv_s2, inv_s2], c, lw, col);
        }
    };

    // `\` in canvas coords (+x right, +y down): x - y = const -> unit normal (1/sqrt2, -1/sqrt2)
    let emit_backslash = |b2: &mut MeshBuilder2D, step: f64| {
        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
        let c_min = (x0 - y1) * inv_s2;
        let c_max = (x1 - y0) * inv_s2;
        let k0 = (c_min / step).ceil() as i64;
        let k1 = (c_max / step).floor() as i64;
        for k in k0..=k1 {
            let c = k as f64 * step;
            push_clipped_rect_line(b2, [x0, y0, x1, y1], [inv_s2, -inv_s2], c, lw, col);
        }
    };

    if counts.horizontal > 0 {
        emit_horizontal(
            b2,
            (HATCH_STEP_PT / counts.horizontal.min(6) as f64).max(0.9),
        );
    }
    if counts.vertical > 0 {
        emit_vertical(b2, (HATCH_STEP_PT / counts.vertical.min(6) as f64).max(0.9));
    }
    if counts.slash > 0 {
        emit_slash(b2, (HATCH_STEP_PT / counts.slash.min(6) as f64).max(0.9));
    }
    if counts.backslash > 0 {
        emit_backslash(
            b2,
            (HATCH_STEP_PT / counts.backslash.min(6) as f64).max(0.9),
        );
    }
    if counts.dots > 0 {
        let dot_k = counts.dots.min(4) as f64;
        let dot_r = if dot_k <= 1.0 {
            HATCH_DOT_R_PT
        } else {
            (HATCH_DOT_R_PT / dot_k.sqrt()).max(0.42)
        };
        let dx0 = rx + dot_r + 0.15;
        let dx1 = rx + rw - dot_r - 0.15;
        let dy0 = ry + dot_r + 0.15;
        let dy1 = ry + rh - dot_r - 0.15;
        if dx1 >= dx0 && dy1 >= dy0 {
            let step = (HATCH_STEP_PT / dot_k).max(1.2);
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
                        push_circle_fill(b2, x, y, dot_r, 8, col);
                        emitted = true;
                    }
                }
            }
            if !emitted && rw >= 3.0 * dot_r && rh >= 3.0 * dot_r {
                push_circle_fill(b2, rx + 0.5 * rw, ry + 0.5 * rh, dot_r, 8, col);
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
        for pair in crossings.as_chunks::<2>().0 {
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
    let counts = hatch.counts();
    let max_d = counts.max_density().max(1) as f64;
    let lw = if max_d <= 1.0 {
        HATCH_LW_PT
    } else {
        (HATCH_LW_PT / max_d.powf(0.30)).clamp(0.35, HATCH_LW_PT)
    };
    if counts.horizontal > 0 {
        let step = (HATCH_STEP_PT / counts.horizontal.min(6) as f64).max(0.9);
        push_clipped_poly_lines(b2, poly, 0.0, 1.0, step, lw, col);
    }
    if counts.vertical > 0 {
        let step = (HATCH_STEP_PT / counts.vertical.min(6) as f64).max(0.9);
        push_clipped_poly_lines(b2, poly, 1.0, 0.0, step, lw, col);
    }
    if counts.slash > 0 {
        let step = (HATCH_STEP_PT / counts.slash.min(6) as f64).max(0.9);
        push_clipped_poly_lines(b2, poly, inv_s2, inv_s2, step, lw, col);
    }
    if counts.backslash > 0 {
        let step = (HATCH_STEP_PT / counts.backslash.min(6) as f64).max(0.9);
        push_clipped_poly_lines(b2, poly, inv_s2, -inv_s2, step, lw, col);
    }
    if counts.dots > 0 {
        let dot_k = counts.dots.min(4) as f64;
        let dot_r = if dot_k <= 1.0 {
            HATCH_DOT_R_PT
        } else {
            (HATCH_DOT_R_PT / dot_k.sqrt()).max(0.42)
        };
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
        let step = (HATCH_STEP_PT / dot_k).max(1.2);
        let min_dist_sq = dot_r * dot_r;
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
                    push_circle_fill(b2, x, y, dot_r, 8, col);
                }
            }
        }
    }
}
