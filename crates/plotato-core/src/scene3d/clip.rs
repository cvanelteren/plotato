//! Exact 3D unit-cube (`[-0.5, 0.5]^3`) clipping for points, line segments, triangles, and quads.

use glam::Vec3;
use plotato_style::Color;

/// Half-extent of the normalized 3D plotting cube `[-0.5, 0.5]^3`.
pub const UNIT_CUBE_HALF: f32 = 0.5;
/// Small boundary tolerance so points lying on the axis limits are never clipped away.
pub const UNIT_CUBE_EPS: f32 = 1e-4;

/// Return `true` when `p` lies inside the normalized 3D unit cube `[-0.5, 0.5]^3` (within tolerance).
#[inline]
pub fn is_in_unit_cube(p: Vec3) -> bool {
    let lim = UNIT_CUBE_HALF + UNIT_CUBE_EPS;
    p.x.is_finite()
        && p.y.is_finite()
        && p.z.is_finite()
        && p.x >= -lim
        && p.x <= lim
        && p.y >= -lim
        && p.y <= lim
        && p.z >= -lim
        && p.z <= lim
}

/// Clip a 3D line segment `(a, b)` against the unit cube `[-0.5, 0.5]^3` using Liang-Barsky.
///
/// Returns `None` if the segment lies completely outside the unit cube.
pub fn clip_segment_to_unit_cube(a: Vec3, b: Vec3) -> Option<(Vec3, Vec3)> {
    if is_in_unit_cube(a) && is_in_unit_cube(b) {
        return Some((a, b));
    }
    let lim = UNIT_CUBE_HALF;
    let d = b - a;
    let mut t0 = 0.0_f32;
    let mut t1 = 1.0_f32;
    let checks = [
        (-d.x, a.x + lim),
        (d.x, lim - a.x),
        (-d.y, a.y + lim),
        (d.y, lim - a.y),
        (-d.z, a.z + lim),
        (d.z, lim - a.z),
    ];
    for (p, q) in checks {
        if p.abs() < 1e-12 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    if t0 > t1 {
        return None;
    }
    Some((a + d * t0, a + d * t1))
}

/// Vertex with unit-cube position, normal, and RGBA color for smooth 3D polygon clipping.
#[derive(Debug, Clone, Copy)]
pub struct ClipVert3d {
    pub pos: Vec3,
    pub normal: Vec3,
    pub color: Color,
}

#[inline]
fn lerp_color(a: Color, b: Color, t: f32) -> Color {
    Color::rgba(
        a.r + (b.r - a.r) * t,
        a.g + (b.g - a.g) * t,
        a.b + (b.b - a.b) * t,
        a.a + (b.a - a.a) * t,
    )
}

#[inline]
fn lerp_vert(a: ClipVert3d, b: ClipVert3d, t: f32) -> ClipVert3d {
    let n = a.normal + (b.normal - a.normal) * t;
    let normal = if a.normal == Vec3::ZERO && b.normal == Vec3::ZERO {
        Vec3::ZERO
    } else {
        n.normalize_or_zero()
    };
    ClipVert3d {
        pos: a.pos + (b.pos - a.pos) * t,
        normal,
        color: lerp_color(a.color, b.color, t),
    }
}

#[inline]
fn signed_plane_dist(p: Vec3, plane_idx: usize) -> f32 {
    let lim = UNIT_CUBE_HALF;
    match plane_idx {
        0 => p.x + lim, // x >= -lim
        1 => lim - p.x, // x <= +lim
        2 => p.y + lim, // y >= -lim
        3 => lim - p.y, // y <= +lim
        4 => p.z + lim, // z >= -lim
        _ => lim - p.z, // z <= +lim
    }
}

/// Clip a convex polygon of [`ClipVert3d`] vertices against the 6 planes of `[-0.5, 0.5]^3`.
///
/// Uses Sutherland-Hodgman clipping with linear interpolation of position, normal, and color.
/// Returns fewer than 3 vertices when the polygon lies completely outside the unit cube.
pub fn clip_polygon_to_unit_cube(input: &[ClipVert3d]) -> Vec<ClipVert3d> {
    if input.len() < 3 {
        return Vec::new();
    }
    if input.iter().all(|v| is_in_unit_cube(v.pos)) {
        return input.to_vec();
    }
    let mut poly = input.to_vec();
    let mut next = Vec::with_capacity(input.len() + 6);
    for plane_idx in 0..6 {
        next.clear();
        let Some(mut prev) = poly.last().copied() else {
            break;
        };
        let mut prev_d = signed_plane_dist(prev.pos, plane_idx);
        for &cur in &poly {
            let cur_d = signed_plane_dist(cur.pos, plane_idx);
            let prev_in = prev_d >= 0.0;
            let cur_in = cur_d >= 0.0;
            if cur_in {
                if !prev_in {
                    let denom = prev_d - cur_d;
                    let t = if denom.abs() > 1e-12 {
                        (prev_d / denom).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    next.push(lerp_vert(prev, cur, t));
                }
                next.push(cur);
            } else if prev_in {
                let denom = prev_d - cur_d;
                let t = if denom.abs() > 1e-12 {
                    (prev_d / denom).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                next.push(lerp_vert(prev, cur, t));
            }
            prev = cur;
            prev_d = cur_d;
        }
        std::mem::swap(&mut poly, &mut next);
    }
    if poly.len() < 3 {
        poly.clear();
    }
    poly
}

/// Clip a convex polygon of unit-cube positions against `[-0.5, 0.5]^3`.
///
/// Used by flat-shaded vector backends (SVG/PDF) where color is uniform across the face.
pub fn clip_positions_to_unit_cube(input: &[Vec3]) -> Vec<Vec3> {
    if input.len() < 3 {
        return Vec::new();
    }
    if input.iter().all(|&p| is_in_unit_cube(p)) {
        return input.to_vec();
    }
    let mut poly = input.to_vec();
    let mut next = Vec::with_capacity(input.len() + 6);
    for plane_idx in 0..6 {
        next.clear();
        let Some(mut prev) = poly.last().copied() else {
            break;
        };
        let mut prev_d = signed_plane_dist(prev, plane_idx);
        for &cur in &poly {
            let cur_d = signed_plane_dist(cur, plane_idx);
            let prev_in = prev_d >= 0.0;
            let cur_in = cur_d >= 0.0;
            if cur_in {
                if !prev_in {
                    let denom = prev_d - cur_d;
                    let t = if denom.abs() > 1e-12 {
                        (prev_d / denom).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    next.push(prev + (cur - prev) * t);
                }
                next.push(cur);
            } else if prev_in {
                let denom = prev_d - cur_d;
                let t = if denom.abs() > 1e-12 {
                    (prev_d / denom).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                next.push(prev + (cur - prev) * t);
            }
            prev = cur;
            prev_d = cur_d;
        }
        std::mem::swap(&mut poly, &mut next);
    }
    if poly.len() < 3 {
        poly.clear();
    }
    poly
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_segment_trims_to_unit_cube_bounds() {
        let (a, b) = clip_segment_to_unit_cube(Vec3::new(-2.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0))
            .expect("crossing segment must survive");
        assert!((a.x + 0.5).abs() < 1e-3);
        assert!((b.x - 0.5).abs() < 1e-3);
        assert!(
            clip_segment_to_unit_cube(Vec3::new(1.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0)).is_none()
        );
    }

    #[test]
    fn clip_polygon_clamps_oversized_quad_to_unit_cube() {
        let quad = [
            Vec3::new(-1.5, -1.5, 0.0),
            Vec3::new(1.5, -1.5, 0.0),
            Vec3::new(1.5, 1.5, 0.0),
            Vec3::new(-1.5, 1.5, 0.0),
        ];
        let clipped = clip_positions_to_unit_cube(&quad);
        assert_eq!(clipped.len(), 4);
        for p in clipped {
            assert!(is_in_unit_cube(p), "vertex {p:?} outside unit cube");
        }
    }
}
