//! Shared 4096-entry RGBA transfer table for CPU and GPU volume raymarching.

use crate::norm::ColorNorm;
use plotato_style::Colormap;

/// Number of entries in [`TransferTable`], shared by CPU software raymarching and GPU 1D/2D LUTs.
pub const TRANSFER_TABLE_LEN: usize = 4096;

/// Precomputed 4096-entry straight-alpha RGBA transfer table combining colormap,
/// scalar normalization, piecewise-linear opacity curve, and step-size opacity correction.
#[derive(Debug, Clone, PartialEq)]
pub struct TransferTable {
    entries: Vec<[f32; 4]>,
}

impl TransferTable {
    /// Build a 4096-entry transfer table from a colormap, norm, scalar window `[vmin, vmax]`,
    /// monotone opacity curve `[(u, alpha)]`, ray step ratio `step / reference_step`, and global
    /// layer opacity `layer_alpha`.
    pub fn build(
        cmap: &Colormap,
        norm: &ColorNorm,
        vmin: f64,
        vmax: f64,
        opacity: &[[f64; 2]],
        step_ratio: f64,
        layer_alpha: f32,
    ) -> Self {
        let mut entries = Vec::with_capacity(TRANSFER_TABLE_LEN);
        let span = vmax - vmin;
        let la = f64::from(layer_alpha.clamp(0.0, 1.0));
        let ratio = if step_ratio.is_finite() && step_ratio > 0.0 {
            step_ratio
        } else {
            1.0
        };
        let denom = (TRANSFER_TABLE_LEN - 1) as f64;
        for i in 0..TRANSFER_TABLE_LEN {
            let u = i as f64 / denom;
            let val = if span.is_finite() { vmin + u * span } else { u };
            let t = norm.normalize(val, vmin, vmax);
            let col = cmap.sample(t);
            let raw_alpha =
                (eval_opacity_curve(opacity, u) * f64::from(col.a) * la).clamp(0.0, 1.0);
            let corrected_alpha = if (ratio - 1.0).abs() > 1e-12 {
                1.0 - (1.0 - raw_alpha).powf(ratio)
            } else {
                raw_alpha
            };
            entries.push([col.r, col.g, col.b, corrected_alpha.clamp(0.0, 1.0) as f32]);
        }
        Self { entries }
    }

    /// Borrow the 4096 `[r, g, b, a]` straight-alpha entries.
    #[inline]
    pub fn entries(&self) -> &[[f32; 4]] {
        &self.entries
    }

    /// Nearest-index lookup matching WGSL `lut(u)` (`floor(clamp(u, 0, 1) * 4095 + 0.5)`).
    #[inline]
    pub fn sample(&self, u: f32) -> [f32; 4] {
        let clamped = if u.is_finite() {
            u.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let idx = ((clamped * (TRANSFER_TABLE_LEN - 1) as f32 + 0.5) as usize)
            .min(TRANSFER_TABLE_LEN - 1);
        self.entries[idx]
    }

    /// Convert the table into tightly packed `4096 * 4` RGBA8 bytes for GPU `Rgba8Unorm` upload.
    pub fn to_rgba8_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(TRANSFER_TABLE_LEN * 4);
        for &[r, g, b, a] in &self.entries {
            out.push((r.clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((g.clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((b.clamp(0.0, 1.0) * 255.0).round() as u8);
            out.push((a.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        out
    }
}

/// Evaluate a sorted piecewise-linear `(u, alpha)` opacity curve at normalized coordinate `u in [0, 1]`.
pub fn eval_opacity_curve(points: &[[f64; 2]], u: f64) -> f64 {
    if points.is_empty() {
        return u.clamp(0.0, 1.0);
    }
    if points.len() == 1 || u <= points[0][0] {
        return points[0][1].clamp(0.0, 1.0);
    }
    let last = points[points.len() - 1];
    if u >= last[0] {
        return last[1].clamp(0.0, 1.0);
    }
    let hi_idx = points.partition_point(|pt| pt[0] < u).min(points.len() - 1);
    let lo_idx = hi_idx.saturating_sub(1);
    let p0 = points[lo_idx];
    let p1 = points[hi_idx];
    let dx = p1[0] - p0[0];
    if dx.abs() <= 1e-15 {
        return p1[1].clamp(0.0, 1.0);
    }
    let t = ((u - p0[0]) / dx).clamp(0.0, 1.0);
    (p0[1] + t * (p1[1] - p0[1])).clamp(0.0, 1.0)
}
