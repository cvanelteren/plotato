//! Studio 3D lighting and octahedral normal codec matching the GPU WGSL shaders.

use crate::spec::Lighting;
use glam::{Vec3, Vec4};

/// Compute the unit view ray direction from the camera to world point `p`.
///
/// Matches the WGSL helper `ray_dir_from_eye(p)`:
/// - Perspective (`eye_h.w == 1`): `normalize(p - eye_h.xyz)`.
/// - Orthographic (`eye_h.w == 0`): `normalize(-eye_h.xyz)`.
#[inline]
pub fn ray_dir_from_eye(p: Vec3, eye_h: Vec4) -> Vec3 {
    (p * eye_h.w - eye_h.truncate()).normalize_or_zero()
}

/// Evaluate the studio Blinn-Phong + view-facing fill shading model on the CPU.
///
/// This is the exact CPU twin of WGSL `shade_studio`: normals flip toward the viewer so both
/// sides of open scientific surfaces are lit, and the specular exponent 32 is evaluated with
/// five multiplications (no `pow`) to match GPU and CPU across platforms.
#[inline]
pub fn shade_studio(rgb: Vec3, n_in: Vec3, p: Vec3, eye_h: Vec4, lighting: &Lighting) -> Vec3 {
    let len2 = n_in.dot(n_in);
    if len2 <= 1e-12 || !len2.is_finite() {
        return rgb;
    }
    let v = -ray_dir_from_eye(p, eye_h);
    let mut n = n_in / len2.sqrt();
    if n.dot(v) < 0.0 {
        n = -n;
    }
    let l = Vec3::from_array(lighting.direction).normalize_or_zero();
    let ndl = n.dot(l).max(0.0);
    let fill = 0.5 + 0.5 * n.dot(v);
    let h = (l + v).normalize_or_zero();
    let ndh = n.dot(h).max(0.0);
    let s2 = ndh * ndh;
    let s4 = s2 * s2;
    let s8 = s4 * s4;
    let s16 = s8 * s8;
    let spec = s16 * s16 * lighting.specular;
    let k = lighting.ambient + lighting.diffuse * ndl + lighting.fill * fill;
    (rgb * k + Vec3::splat(spec)).clamp(Vec3::ZERO, Vec3::ONE)
}

/// Encode a unit 3D normal into an octahedral `Snorm16x2` pair (`[-32767, 32767]`).
#[inline]
pub fn oct_encode_snorm16(n_in: Vec3) -> [i16; 2] {
    let n = n_in.normalize_or_zero();
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    if l1 <= 1e-12 || !l1.is_finite() {
        return [0, 0];
    }
    let mut ox = n.x / l1;
    let mut oy = n.y / l1;
    if n.z < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        let nx = (1.0 - oy.abs()) * sx;
        let ny = (1.0 - ox.abs()) * sy;
        ox = nx;
        oy = ny;
    }
    let qx = (ox.clamp(-1.0, 1.0) * 32767.0).round() as i16;
    let qy = (oy.clamp(-1.0, 1.0) * 32767.0).round() as i16;
    [qx, qy]
}

/// Decode an octahedral `Snorm16x2` normal pair back to a unit 3D vector, matching WGSL `oct_decode`.
#[inline]
pub fn oct_decode_snorm16(e: [i16; 2]) -> Vec3 {
    let ex = (f32::from(e[0]) / 32767.0).clamp(-1.0, 1.0);
    let ey = (f32::from(e[1]) / 32767.0).clamp(-1.0, 1.0);
    let mut v = Vec3::new(ex, ey, 1.0 - ex.abs() - ey.abs());
    let t = (-v.z).max(0.0);
    v.x += if v.x >= 0.0 { -t } else { t };
    v.y += if v.y >= 0.0 { -t } else { t };
    v.normalize_or_zero()
}
