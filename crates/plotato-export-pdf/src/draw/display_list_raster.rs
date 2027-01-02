//! Separable premultiplied-alpha raster resampling for PDF export.
//!
//! PDF viewers interpolate color channels and soft-mask (`SMask`) alpha independently,
//! which leaks hidden RGB values of transparent pixels into bilinear edges. When a PDF
//! image requests bilinear interpolation and has spatially varying alpha, this module
//! pre-filters the visible UV sub-interval in premultiplied RGBA space on a display-grade
//! grid and emits an uninterpolated PDF Image XObject so PDF viewers reproduce exact
//! premultiplied blending.
//!
//! Filtering is chosen **independently per axis**: any axis whose source span exceeds
//! `1.5x` the output pixel count uses premultiplied box averaging so thin features never
//! vanish between taps, while any magnified/unminified axis keeps premultiplied 2-tap
//! bilinear interpolation so smooth gradients stay continuous.

/// Returns `true` when the RGBA8 buffer contains at least two distinct alpha values.
pub(super) fn has_varying_alpha(rgba: &[u8]) -> bool {
    let mut iter = rgba.as_chunks::<4>().0.iter();
    let Some(first) = iter.next() else {
        return false;
    };
    let a0 = first[3];
    iter.any(|px| px[3] != a0)
}

#[inline]
fn fetch_premul(rgba: &[u8], sw: usize, r: usize, c: usize) -> [f32; 4] {
    let base = (r * sw + c) * 4;
    let a = f32::from(rgba[base + 3]) / 255.0;
    [
        (f32::from(rgba[base]) / 255.0) * a,
        (f32::from(rgba[base + 1]) / 255.0) * a,
        (f32::from(rgba[base + 2]) / 255.0) * a,
        a,
    ]
}

#[derive(Clone, Copy)]
struct BoxSpan {
    start: usize,
    end: usize,
    first_w: f32,
    last_w: f32,
    inv_total: f32,
}

impl BoxSpan {
    #[inline]
    fn from_bounds(f0: f64, f1: f64, max_idx: usize) -> Self {
        let start = (f0.floor() as usize).min(max_idx);
        if f1 <= f0 + 1e-12 {
            return Self {
                start,
                end: start,
                first_w: 1.0,
                last_w: 1.0,
                inv_total: 1.0,
            };
        }
        let end = ((f1.ceil() as usize).saturating_sub(1)).clamp(start, max_idx);
        if start == end {
            return Self {
                start,
                end: start,
                first_w: 1.0,
                last_w: 1.0,
                inv_total: 1.0,
            };
        }
        let first_w = ((start + 1) as f64 - f0).clamp(0.0, 1.0);
        let last_w = (f1 - (end as f64)).clamp(0.0, 1.0);
        let interior = (end - start - 1) as f64;
        let total = first_w + interior + last_w;
        if total <= 1e-12 {
            return Self {
                start,
                end: start,
                first_w: 1.0,
                last_w: 1.0,
                inv_total: 1.0,
            };
        }
        Self {
            start,
            end,
            first_w: first_w as f32,
            last_w: last_w as f32,
            inv_total: (1.0 / total) as f32,
        }
    }

    #[inline]
    fn weight_at(&self, idx: usize) -> f32 {
        if idx == self.start {
            self.first_w
        } else if idx == self.end {
            self.last_w
        } else {
            1.0
        }
    }
}

enum AxisFilter {
    /// 2-tap linear interpolation `(idx0, idx1, frac)` per output sample.
    Bilinear(Vec<(usize, usize, f32)>),
    /// Exact fractional-coverage box footprint averaged per output sample.
    BoxAvg(Vec<BoxSpan>),
}

fn build_axis_filter(src_dim: usize, out_dim: usize, t0: f64, dt: f64) -> AxisFilter {
    let max_idx = src_dim.saturating_sub(1);
    let src_f = src_dim as f64;
    if dt * src_f > (out_dim as f64) * 1.5 {
        let mut spans = Vec::with_capacity(out_dim);
        for o in 0..out_dim {
            let ta = t0 + (o as f64) / (out_dim as f64) * dt;
            let tb = t0 + ((o + 1) as f64) / (out_dim as f64) * dt;
            let f0 = (ta * src_f).clamp(0.0, src_f);
            let f1 = (tb * src_f).clamp(f0, src_f);
            spans.push(BoxSpan::from_bounds(f0, f1, max_idx));
        }
        AxisFilter::BoxAvg(spans)
    } else {
        let mut taps = Vec::with_capacity(out_dim);
        for o in 0..out_dim {
            let t = t0 + (o as f64 + 0.5) / (out_dim as f64) * dt;
            let f = (t * src_f - 0.5).clamp(0.0, max_idx as f64);
            let i0 = f.floor() as usize;
            let i1 = (i0 + 1).min(max_idx);
            let frac = (f - i0 as f64) as f32;
            taps.push((i0, i1, frac));
        }
        AxisFilter::Bilinear(taps)
    }
}

fn filter_row_premul(
    src_rgba: &[u8],
    sw: usize,
    row: usize,
    x_filter: &AxisFilter,
    dst: &mut [[f32; 4]],
) {
    match x_filter {
        AxisFilter::Bilinear(taps) => {
            for (slot, &(x0, x1, tx)) in dst.iter_mut().zip(taps.iter()) {
                let p0 = fetch_premul(src_rgba, sw, row, x0);
                if x0 == x1 {
                    *slot = p0;
                } else {
                    let p1 = fetch_premul(src_rgba, sw, row, x1);
                    let w0 = 1.0 - tx;
                    *slot = [
                        p0[0] * w0 + p1[0] * tx,
                        p0[1] * w0 + p1[1] * tx,
                        p0[2] * w0 + p1[2] * tx,
                        p0[3] * w0 + p1[3] * tx,
                    ];
                }
            }
        }
        AxisFilter::BoxAvg(spans) => {
            for (slot, span) in dst.iter_mut().zip(spans.iter()) {
                let mut pr = 0.0f32;
                let mut pg = 0.0f32;
                let mut pb = 0.0f32;
                let mut pa = 0.0f32;
                for c in span.start..=span.end {
                    let w = span.weight_at(c);
                    let p = fetch_premul(src_rgba, sw, row, c);
                    pr += p[0] * w;
                    pg += p[1] * w;
                    pb += p[2] * w;
                    pa += p[3] * w;
                }
                let inv = span.inv_total;
                *slot = [pr * inv, pg * inv, pb * inv, pa * inv];
            }
        }
    }
}

#[inline]
fn write_unpremul_pixel(p: [f32; 4], out_px: &mut [u8; 4]) {
    if p[3] > 1e-6 {
        let inv_a = 255.0 / p[3];
        out_px[0] = (p[0] * inv_a).round().clamp(0.0, 255.0) as u8;
        out_px[1] = (p[1] * inv_a).round().clamp(0.0, 255.0) as u8;
        out_px[2] = (p[2] * inv_a).round().clamp(0.0, 255.0) as u8;
        out_px[3] = (p[3] * 255.0).round().clamp(0.0, 255.0) as u8;
    }
}

/// Premultiplied-alpha separable resample for a visible UV sub-interval `(u0..u1, v0..v1)`
/// of a PDF image with spatially varying alpha.
pub(super) fn premul_bilinear_resample_for_pdf(
    src_rgba: &[u8],
    src_w: u32,
    src_h: u32,
    uv: (f64, f64, f64, f64),
    dest_w_pt: f64,
    dest_h_pt: f64,
) -> (u32, u32, Vec<u8>) {
    const SCALE_PER_PT: f64 = 3.0;
    const MAX_DIM: u32 = 1536;
    let (u0, u1, v0, v1) = uv;
    let sw = src_w as usize;
    let sh = src_h as usize;
    if sw == 0 || sh == 0 || src_rgba.len() < sw.saturating_mul(sh).saturating_mul(4) {
        return (1, 1, vec![0u8; 4]);
    }
    let du = (u1 - u0).max(0.0);
    let dv = (v1 - v0).max(0.0);
    let vis_src_w = (du * (src_w as f64)).ceil().clamp(1.0, MAX_DIM as f64) as u32;
    let vis_src_h = (dv * (src_h as f64)).ceil().clamp(1.0, MAX_DIM as f64) as u32;
    let out_w = if src_w <= 1 {
        1
    } else {
        ((dest_w_pt * SCALE_PER_PT).ceil().clamp(2.0, MAX_DIM as f64) as u32)
            .max(vis_src_w)
            .clamp(2, MAX_DIM)
    };
    let out_h = if src_h <= 1 {
        1
    } else {
        ((dest_h_pt * SCALE_PER_PT).ceil().clamp(2.0, MAX_DIM as f64) as u32)
            .max(vis_src_h)
            .clamp(2, MAX_DIM)
    };

    let ow = out_w as usize;
    let oh = out_h as usize;
    let x_filter = build_axis_filter(sw, ow, u0, du);
    let y_filter = build_axis_filter(sh, oh, v0, dv);
    let mut out = vec![0u8; ow * oh * 4];

    match y_filter {
        AxisFilter::Bilinear(y_taps) => {
            let mut slot0: (Option<usize>, Vec<[f32; 4]>) = (None, vec![[0.0; 4]; ow]);
            let mut slot1: (Option<usize>, Vec<[f32; 4]>) = (None, vec![[0.0; 4]; ow]);
            for (oy, &(y0, y1, ty)) in y_taps.iter().enumerate() {
                if slot0.0 != Some(y0) {
                    if slot1.0 == Some(y0) {
                        std::mem::swap(&mut slot0, &mut slot1);
                    } else {
                        filter_row_premul(src_rgba, sw, y0, &x_filter, &mut slot0.1);
                        slot0.0 = Some(y0);
                    }
                }
                let dst_row = &mut out[oy * ow * 4..(oy + 1) * ow * 4];
                if y1 == y0 {
                    for (ox, px) in dst_row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        write_unpremul_pixel(slot0.1[ox], px);
                    }
                } else {
                    if slot1.0 != Some(y1) {
                        filter_row_premul(src_rgba, sw, y1, &x_filter, &mut slot1.1);
                        slot1.0 = Some(y1);
                    }
                    let wy0 = 1.0 - ty;
                    for (ox, px) in dst_row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        let a = slot0.1[ox];
                        let b = slot1.1[ox];
                        let blended = [
                            a[0] * wy0 + b[0] * ty,
                            a[1] * wy0 + b[1] * ty,
                            a[2] * wy0 + b[2] * ty,
                            a[3] * wy0 + b[3] * ty,
                        ];
                        write_unpremul_pixel(blended, px);
                    }
                }
            }
        }
        AxisFilter::BoxAvg(y_spans) => {
            let mut cached_row: (Option<usize>, Vec<[f32; 4]>) = (None, vec![[0.0; 4]; ow]);
            let mut acc_row = vec![[0.0f32; 4]; ow];
            for (oy, span) in y_spans.iter().enumerate() {
                acc_row.fill([0.0; 4]);
                for r in span.start..=span.end {
                    let w = span.weight_at(r);
                    if cached_row.0 != Some(r) {
                        filter_row_premul(src_rgba, sw, r, &x_filter, &mut cached_row.1);
                        cached_row.0 = Some(r);
                    }
                    for (acc, &v) in acc_row.iter_mut().zip(cached_row.1.iter()) {
                        acc[0] += v[0] * w;
                        acc[1] += v[1] * w;
                        acc[2] += v[2] * w;
                        acc[3] += v[3] * w;
                    }
                }
                let inv = span.inv_total;
                let dst_row = &mut out[oy * ow * 4..(oy + 1) * ow * 4];
                for (ox, px) in dst_row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let a = acc_row[ox];
                    write_unpremul_pixel([a[0] * inv, a[1] * inv, a[2] * inv, a[3] * inv], px);
                }
            }
        }
    }

    (out_w, out_h, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separable_filter_keeps_vertical_gradient_when_horizontal_minifies() {
        for width in [1536u32, 1537, 2048, 4096] {
            let mut rgba = vec![0u8; (width as usize) * 2 * 4];
            for c in 0..(width as usize) {
                let top = c * 4;
                rgba[top..top + 4].copy_from_slice(&[255, 0, 0, 255]);
                let bot = ((width as usize) + c) * 4;
                rgba[bot..bot + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
            // Introduce varying alpha on one corner to match the varying-alpha PDF trigger.
            rgba[3] = 254;
            let (ow, oh, out) = premul_bilinear_resample_for_pdf(
                &rgba,
                width,
                2,
                (0.0, 1.0, 0.0, 1.0),
                100.0,
                100.0,
            );
            assert!(oh >= 100);
            let mid_x = (ow as usize) / 2;
            let sample_g = |frac: f64| -> u8 {
                let oy = ((frac * (oh as f64)).floor() as usize).min(oh as usize - 1);
                out[(oy * (ow as usize) + mid_x) * 4 + 1]
            };
            let g_mid = sample_g(0.5);
            assert!(
                (i32::from(g_mid) - 128).abs() <= 2,
                "width={width}: expected midpoint green ~128, got {g_mid}"
            );
            let g_q1 = sample_g(0.375);
            let g_q3 = sample_g(0.625);
            assert!(
                g_q1 > 40 && g_q1 < 90 && g_q3 > 165 && g_q3 < 215,
                "width={width}: expected smooth vertical gradient, got q1={g_q1}, mid={g_mid}, q3={g_q3}"
            );
        }
    }

    #[test]
    fn separable_filter_keeps_horizontal_gradient_when_vertical_minifies() {
        for height in [1536u32, 1537, 2048, 4096] {
            let mut rgba = vec![0u8; 2 * (height as usize) * 4];
            for r in 0..(height as usize) {
                let left = (r * 2) * 4;
                rgba[left..left + 4].copy_from_slice(&[255, 0, 0, 255]);
                let right = (r * 2 + 1) * 4;
                rgba[right..right + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
            rgba[3] = 254;
            let (ow, oh, out) = premul_bilinear_resample_for_pdf(
                &rgba,
                2,
                height,
                (0.0, 1.0, 0.0, 1.0),
                100.0,
                100.0,
            );
            assert!(ow >= 100);
            let mid_y = (oh as usize) / 2;
            let sample_g = |frac: f64| -> u8 {
                let ox = ((frac * (ow as f64)).floor() as usize).min(ow as usize - 1);
                out[(mid_y * (ow as usize) + ox) * 4 + 1]
            };
            let g_mid = sample_g(0.5);
            assert!(
                (i32::from(g_mid) - 128).abs() <= 2,
                "height={height}: expected midpoint green ~128, got {g_mid}"
            );
            let g_q1 = sample_g(0.375);
            let g_q3 = sample_g(0.625);
            assert!(
                g_q1 > 40 && g_q1 < 90 && g_q3 > 165 && g_q3 < 215,
                "height={height}: expected smooth horizontal gradient, got q1={g_q1}, mid={g_mid}, q3={g_q3}"
            );
        }
    }

    #[test]
    fn fractional_box_average_keeps_uniform_alternating_alpha_both_orientations() {
        for n in [3072u32, 3073, 3074] {
            let mut h_rgba = vec![0u8; 2 * (n as usize) * 4];
            for r in 0..2 {
                for c in (0..(n as usize)).step_by(2) {
                    let i = (r * (n as usize) + c) * 4;
                    h_rgba[i..i + 4].copy_from_slice(&[255, 0, 0, 255]);
                }
            }
            let (ow, _oh, out_h) =
                premul_bilinear_resample_for_pdf(&h_rgba, n, 2, (0.0, 1.0, 0.0, 1.0), 144.0, 144.0);
            for ox in 0..(ow as usize) {
                let a = out_h[ox * 4 + 3];
                assert!(
                    (127..=128).contains(&a),
                    "2x{n} col {ox}: expected alpha in 127..=128, got {a}"
                );
            }

            let mut v_rgba = vec![0u8; (n as usize) * 2 * 4];
            for r in (0..(n as usize)).step_by(2) {
                for c in 0..2 {
                    let i = (r * 2 + c) * 4;
                    v_rgba[i..i + 4].copy_from_slice(&[255, 0, 0, 255]);
                }
            }
            let (ow_v, oh_v, out_v) =
                premul_bilinear_resample_for_pdf(&v_rgba, 2, n, (0.0, 1.0, 0.0, 1.0), 144.0, 144.0);
            for oy in 0..(oh_v as usize) {
                let a = out_v[oy * (ow_v as usize) * 4 + 3];
                assert!(
                    (127..=128).contains(&a),
                    "{n}x2 row {oy}: expected alpha in 127..=128, got {a}"
                );
            }
        }
    }
}
