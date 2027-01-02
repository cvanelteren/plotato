//! Nonlinear data-axis raster resampling for [`super::PaintCmd::Raster`].
//!
//! When a raster image is placed in [`super::CoordSpace::Data`] on an axis with a
//! non-affine scale (`log`, `symlog`, `logit`, `power`, `asinh`, `logicle`, etc.),
//! stretching a flat rectangle across two corners misregisters interior pixels.
//! This module resamples the source RGBA8 grid against the exact inverse display-to-data
//! scale transform once in `plotato-core` so SVG, PDF, CPU, WGPU, Typst, and HTML all
//! receive pixel-exact nonlinear registration.

use super::command::DisplayRect;
use super::ordering::{MappedRect, rotate_screen_pt};
use crate::scale::{ScaleKind, scale_forward, scale_inverse};
use crate::spec::Interpolation;

/// Axis scale and bound metadata allowing exact inverse display-to-data resampling.
#[derive(Debug, Clone, Copy)]
pub struct AxisScaleTransform<'a> {
    pub xscale: &'a ScaleKind,
    pub yscale: &'a ScaleKind,
    pub x_bounds: (f64, f64),
    pub y_bounds: (f64, f64),
    pub invert_x: bool,
    pub invert_y: bool,
}

#[inline]
fn is_affine_scale(scale: &ScaleKind) -> bool {
    matches!(
        scale,
        ScaleKind::Linear | ScaleKind::DateTime | ScaleKind::Categorical(_)
    )
}

impl AxisScaleTransform<'_> {
    /// Returns `true` when either x or y uses a non-affine scale transform.
    #[inline]
    pub fn is_nonlinear(&self) -> bool {
        !is_affine_scale(self.xscale) || !is_affine_scale(self.yscale)
    }

    /// Clip any out-of-domain endpoints of a data-space raster extent (such as
    /// nonpositive limits on a log axis) against the visible axis bounds while
    /// preserving valid endpoints. Returns `None` when no visible positive-area
    /// overlap exists.
    pub(crate) fn clip_data_rect_to_visible(&self, rect: DisplayRect) -> Option<DisplayRect> {
        let rx0 = rect.x.min(rect.x + rect.width);
        let rx1 = rect.x.max(rect.x + rect.width);
        let ry0 = rect.y.min(rect.y + rect.height);
        let ry1 = rect.y.max(rect.y + rect.height);
        let vx0 = self.x_bounds.0.min(self.x_bounds.1);
        let vx1 = self.x_bounds.0.max(self.x_bounds.1);
        let vy0 = self.y_bounds.0.min(self.y_bounds.1);
        let vy1 = self.y_bounds.0.max(self.y_bounds.1);

        let ix0 = if scale_forward(rx0, self.xscale).is_finite() {
            rx0
        } else {
            rx0.max(vx0)
        };
        let ix1 = if scale_forward(rx1, self.xscale).is_finite() {
            rx1
        } else {
            rx1.min(vx1)
        };
        let iy0 = if scale_forward(ry0, self.yscale).is_finite() {
            ry0
        } else {
            ry0.max(vy0)
        };
        let iy1 = if scale_forward(ry1, self.yscale).is_finite() {
            ry1
        } else {
            ry1.min(vy1)
        };
        if !ix0.is_finite()
            || !ix1.is_finite()
            || !iy0.is_finite()
            || !iy1.is_finite()
            || ix1 <= ix0
            || iy1 <= iy0
        {
            return None;
        }
        Some(DisplayRect::new(ix0, iy0, ix1 - ix0, iy1 - iy0))
    }

    #[inline]
    fn unmap_x(&self, px: f64, plot_x: f64, plot_w: f64, fmin_x: f64, fmax_x: f64) -> f64 {
        let mut tx = (px - plot_x) / plot_w;
        if self.invert_x {
            tx = 1.0 - tx;
        }
        scale_inverse(fmin_x + tx * (fmax_x - fmin_x), self.xscale)
    }

    #[inline]
    fn unmap_y(&self, py: f64, plot_y: f64, plot_h: f64, fmin_y: f64, fmax_y: f64) -> f64 {
        let mut ty = 1.0 - (py - plot_y) / plot_h;
        if self.invert_y {
            ty = 1.0 - ty;
        }
        scale_inverse(fmin_y + ty * (fmax_y - fmin_y), self.yscale)
    }
}

#[inline]
fn sample_nearest(
    rgba: &[u8],
    src_w: usize,
    src_h: usize,
    u: f64,
    v: f64,
    eff_alpha: f32,
) -> [u8; 4] {
    let sc = ((u * src_w as f64).floor() as isize).clamp(0, src_w as isize - 1) as usize;
    let sr = ((v * src_h as f64).floor() as isize).clamp(0, src_h as isize - 1) as usize;
    let base = (sr * src_w + sc) * 4;
    let a = ((rgba[base + 3] as f32) * eff_alpha)
        .round()
        .clamp(0.0, 255.0) as u8;
    [rgba[base], rgba[base + 1], rgba[base + 2], a]
}

#[inline]
fn sample_bilinear_premul(
    rgba: &[u8],
    src_w: usize,
    src_h: usize,
    u: f64,
    v: f64,
    eff_alpha: f32,
) -> [u8; 4] {
    let fx = (u * src_w as f64 - 0.5).clamp(0.0, (src_w - 1) as f64);
    let fy = (v * src_h as f64 - 0.5).clamp(0.0, (src_h - 1) as f64);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(src_w - 1);
    let y1 = (y0 + 1).min(src_h - 1);
    let tx = (fx - x0 as f64) as f32;
    let ty = (fy - y0 as f64) as f32;
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;

    let fetch = |r: usize, c: usize| -> [f32; 4] {
        let base = (r * src_w + c) * 4;
        let a = (rgba[base + 3] as f32 / 255.0) * eff_alpha;
        [
            (rgba[base] as f32 / 255.0) * a,
            (rgba[base + 1] as f32 / 255.0) * a,
            (rgba[base + 2] as f32 / 255.0) * a,
            a,
        ]
    };
    let p00 = fetch(y0, x0);
    let p10 = fetch(y0, x1);
    let p01 = fetch(y1, x0);
    let p11 = fetch(y1, x1);

    let pr = p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11;
    let pg = p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11;
    let pb = p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11;
    let pa = p00[3] * w00 + p10[3] * w10 + p01[3] * w01 + p11[3] * w11;
    if pa <= 1e-6 {
        return [0, 0, 0, 0];
    }
    let inv_a = 255.0 / pa;
    [
        (pr * inv_a).round().clamp(0.0, 255.0) as u8,
        (pg * inv_a).round().clamp(0.0, 255.0) as u8,
        (pb * inv_a).round().clamp(0.0, 255.0) as u8,
        (pa * 255.0).round().clamp(0.0, 255.0) as u8,
    ]
}

/// Inputs for [`resample_raster_nonlinear`].
pub(crate) struct NonlinearResampleInput<'a> {
    pub rect: DisplayRect,
    pub mapped: MappedRect,
    pub plot_box: (f64, f64, f64, f64),
    pub canvas_bounds: Option<(f64, f64, f64, f64)>,
    pub clip_on: bool,
    pub rotation_deg: f64,
    pub scales: AxisScaleTransform<'a>,
    pub src_w: u32,
    pub src_h: u32,
    pub rgba: &'a [u8],
    pub eff_alpha: f32,
    pub interpolation: Interpolation,
}

/// Resample a data-space RGBA8 raster onto an output grid aligned with `scales`.
///
/// Intersects the destination sampling box with the visible viewport (exact `plot_box`
/// when `clip_on`, or full figure/page `canvas_bounds` when unclipped) while mapping
/// inverse coordinates against the original full `rect`, so zoomed log/symlog plots
/// retain full display resolution without wasting samples off-screen or truncating
/// unclipped features inside the figure page.
/// Returns `(emit_rect, out_w, out_h, emit_rotation_deg)`.
pub(crate) fn resample_raster_nonlinear(
    input: &NonlinearResampleInput<'_>,
    out: &mut Vec<u8>,
) -> Option<(MappedRect, u32, u32, f64)> {
    let NonlinearResampleInput {
        rect,
        mapped,
        plot_box: (plot_x, plot_y, plot_w, plot_h),
        canvas_bounds,
        clip_on,
        rotation_deg,
        scales,
        src_w,
        src_h,
        rgba,
        eff_alpha,
        interpolation,
    } = *input;
    if plot_w <= 0.0 || plot_h <= 0.0 || rect.width.abs() < 1e-30 || rect.height.abs() < 1e-30 {
        return None;
    }
    let fmin_x = scale_forward(scales.x_bounds.0, scales.xscale);
    let fmax_x = scale_forward(scales.x_bounds.1, scales.xscale);
    let fmin_y = scale_forward(scales.y_bounds.0, scales.yscale);
    let fmax_y = scale_forward(scales.y_bounds.1, scales.yscale);
    if !fmin_x.is_finite() || !fmax_x.is_finite() || !fmin_y.is_finite() || !fmax_y.is_finite() {
        return None;
    }

    let vis_bounds: Option<(f64, f64, f64, f64)> = if clip_on {
        Some((plot_x, plot_y, plot_x + plot_w, plot_y + plot_h))
    } else {
        canvas_bounds
            .filter(|&(_, _, w, h)| w > 0.0 && h > 0.0)
            .map(|(x, y, w, h)| (x, y, x + w, y + h))
    };

    let rotated = rotation_deg.abs() > 1e-6;
    let bake_rotation = rotated
        && vis_bounds.is_some_and(|(vx0, vy0, vx1, vy1)| {
            mapped.width > (vx1 - vx0) * 1.5 || mapped.height > (vy1 - vy0) * 1.5
        });

    let (sample_x, sample_y, sample_w, sample_h, emit_rot) = if bake_rotation {
        let pivot = [
            mapped.x + 0.5 * mapped.width,
            mapped.y + 0.5 * mapped.height,
        ];
        let corners = [
            rotate_screen_pt([mapped.x, mapped.y], pivot, rotation_deg),
            rotate_screen_pt([mapped.x + mapped.width, mapped.y], pivot, rotation_deg),
            rotate_screen_pt(
                [mapped.x + mapped.width, mapped.y + mapped.height],
                pivot,
                rotation_deg,
            ),
            rotate_screen_pt([mapped.x, mapped.y + mapped.height], pivot, rotation_deg),
        ];
        let mut bx0 = f64::INFINITY;
        let mut by0 = f64::INFINITY;
        let mut bx1 = f64::NEG_INFINITY;
        let mut by1 = f64::NEG_INFINITY;
        for [cx, cy] in corners {
            bx0 = bx0.min(cx);
            by0 = by0.min(cy);
            bx1 = bx1.max(cx);
            by1 = by1.max(cy);
        }
        if let Some((vx0, vy0, vx1, vy1)) = vis_bounds {
            bx0 = bx0.max(vx0);
            by0 = by0.max(vy0);
            bx1 = bx1.min(vx1);
            by1 = by1.min(vy1);
        }
        if bx1 <= bx0 || by1 <= by0 {
            return None;
        }
        (bx0, by0, bx1 - bx0, by1 - by0, 0.0)
    } else if !rotated && let Some((vx0, vy0, vx1, vy1)) = vis_bounds {
        let sx0 = mapped.x.max(vx0);
        let sy0 = mapped.y.max(vy0);
        let sx1 = (mapped.x + mapped.width).min(vx1);
        let sy1 = (mapped.y + mapped.height).min(vy1);
        if sx1 <= sx0 || sy1 <= sy0 {
            return None;
        }
        (sx0, sy0, sx1 - sx0, sy1 - sy0, 0.0)
    } else {
        (
            mapped.x,
            mapped.y,
            mapped.width,
            mapped.height,
            rotation_deg,
        )
    };

    const MIN_OUT_DIM: u32 = 128;
    const MAX_OUT_DIM: u32 = 1536;
    let target_w =
        ((sample_w * 3.0).ceil().clamp(1.0, MAX_OUT_DIM as f64) as u32).max(src_w.min(MAX_OUT_DIM));
    let target_h =
        ((sample_h * 3.0).ceil().clamp(1.0, MAX_OUT_DIM as f64) as u32).max(src_h.min(MAX_OUT_DIM));
    let out_w = target_w.clamp(MIN_OUT_DIM, MAX_OUT_DIM);
    let out_h = target_h.clamp(MIN_OUT_DIM, MAX_OUT_DIM);
    let sw = src_w as usize;
    let sh = src_h as usize;

    out.clear();
    out.resize((out_w as usize) * (out_h as usize) * 4, 0);

    if bake_rotation {
        let pivot = [
            mapped.x + 0.5 * mapped.width,
            mapped.y + 0.5 * mapped.height,
        ];
        let mx1 = mapped.x + mapped.width;
        let my1 = mapped.y + mapped.height;
        for oy in 0..(out_h as usize) {
            let py = sample_y + ((oy as f64) + 0.5) / (out_h as f64) * sample_h;
            let row_off = oy * (out_w as usize) * 4;
            for ox in 0..(out_w as usize) {
                let px = sample_x + ((ox as f64) + 0.5) / (out_w as f64) * sample_w;
                let [ux, uy] = rotate_screen_pt([px, py], pivot, -rotation_deg);
                if ux < mapped.x || ux > mx1 || uy < mapped.y || uy > my1 {
                    continue;
                }
                let dx = scales.unmap_x(ux, plot_x, plot_w, fmin_x, fmax_x);
                let dy = scales.unmap_y(uy, plot_y, plot_h, fmin_y, fmax_y);
                let u = (dx - rect.x) / rect.width;
                let v = 1.0 - (dy - rect.y) / rect.height;
                if !u.is_finite()
                    || !v.is_finite()
                    || !(0.0..=1.0).contains(&u)
                    || !(0.0..=1.0).contains(&v)
                {
                    continue;
                }
                let sample = match interpolation {
                    Interpolation::Nearest => sample_nearest(rgba, sw, sh, u, v, eff_alpha),
                    Interpolation::Bilinear => {
                        sample_bilinear_premul(rgba, sw, sh, u, v, eff_alpha)
                    }
                };
                let idx = row_off + ox * 4;
                out[idx..idx + 4].copy_from_slice(&sample);
            }
        }
    } else {
        // Precompute source u per output column and source v per output row.
        let mut u_col = vec![f64::NAN; out_w as usize];
        for (ox, u_slot) in u_col.iter_mut().enumerate() {
            let px = sample_x + ((ox as f64) + 0.5) / (out_w as f64) * sample_w;
            let dx = scales.unmap_x(px, plot_x, plot_w, fmin_x, fmax_x);
            if dx.is_finite() {
                *u_slot = (dx - rect.x) / rect.width;
            }
        }

        let mut v_row = vec![f64::NAN; out_h as usize];
        for (oy, v_slot) in v_row.iter_mut().enumerate() {
            let py = sample_y + ((oy as f64) + 0.5) / (out_h as f64) * sample_h;
            let dy = scales.unmap_y(py, plot_y, plot_h, fmin_y, fmax_y);
            if dy.is_finite() {
                *v_slot = 1.0 - (dy - rect.y) / rect.height;
            }
        }

        for (oy, &v) in v_row.iter().enumerate() {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                continue;
            }
            let row_off = oy * (out_w as usize) * 4;
            for (ox, &u) in u_col.iter().enumerate() {
                if !u.is_finite() || !(0.0..=1.0).contains(&u) {
                    continue;
                }
                let px = match interpolation {
                    Interpolation::Nearest => sample_nearest(rgba, sw, sh, u, v, eff_alpha),
                    Interpolation::Bilinear => {
                        sample_bilinear_premul(rgba, sw, sh, u, v, eff_alpha)
                    }
                };
                let idx = row_off + ox * 4;
                out[idx..idx + 4].copy_from_slice(&px);
            }
        }
    }

    let emit_rect = MappedRect {
        x: sample_x,
        y: sample_y,
        width: sample_w,
        height: sample_h,
        flip_x: false,
        flip_y: false,
        p0: [sample_x, sample_y + sample_h],
        p1: [sample_x + sample_w, sample_y],
    };
    Some((emit_rect, out_w, out_h, emit_rot))
}
