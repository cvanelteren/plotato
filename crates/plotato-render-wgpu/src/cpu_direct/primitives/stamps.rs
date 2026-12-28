//! Pre-rendered uniform and per-point color-tinted marker stamps for fast CPU scatter blitting.

use plotato_core::ColorNorm;
use plotato_style::{Color, MarkerShape};
use resvg::tiny_skia::{Mask, Pixmap, PixmapPaint, Transform};

use super::markers::{MarkerStyle, draw_marker_px};
use crate::cpu_direct::ClipCtx;

/// Compact non-zero pixel entry in a pre-rendered marker stamp.
#[derive(Clone, Copy)]
struct StampPixel {
    dx: u16,
    dy: u16,
    rgba: [u8; 4],
}

fn extract_nonzero_pixels(pixmap: &Pixmap) -> Vec<StampPixel> {
    let w = pixmap.width() as usize;
    let h = pixmap.height() as usize;
    let data = pixmap.data();
    let mut out = Vec::with_capacity((w * h) / 2);
    for sy in 0..h {
        let row = &data[sy * w * 4..(sy + 1) * w * 4];
        for (sx, sp) in row.as_chunks::<4>().0.iter().enumerate() {
            if sp[3] != 0 {
                out.push(StampPixel {
                    dx: sx as u16,
                    dy: sy as u16,
                    rgba: *sp,
                });
            }
        }
    }
    out
}

/// Pre-rendered marker stamp for fast blitting of uniform-size, uniform-color markers.
pub(in crate::cpu_direct) struct MarkerStamp {
    pixmap: Pixmap,
    nonzero: Vec<StampPixel>,
    half: i32,
}

impl MarkerStamp {
    pub(in crate::cpu_direct) fn build(shape: MarkerShape, style: MarkerStyle) -> Option<Self> {
        if shape == MarkerShape::None
            || !style.size_px.is_finite()
            || style.size_px <= 0.0
            || style.size_px > 64.0
        {
            return None;
        }
        let r = 0.5 * style.size_px;
        let half = (r * 1.3 + style.edgewidth_px + 2.0).ceil() as i32;
        let dim = (2 * half + 1) as u32;
        let mut stamp = Pixmap::new(dim, dim)?;
        let center = half as f32 + 0.5;
        draw_marker_px(&mut stamp, shape, (center, center), style, None);
        let nonzero = extract_nonzero_pixels(&stamp);
        Some(Self {
            pixmap: stamp,
            nonzero,
            half,
        })
    }

    /// Fast premultiplied SourceOver blit for stamps strictly inside the unclipped interior
    /// of the plot box (zero mask sampling, iterates only non-zero stamp pixels).
    #[inline]
    pub(in crate::cpu_direct) fn blit_interior_unchecked(
        &self,
        dst: &mut Pixmap,
        dst_x: i32,
        dst_y: i32,
    ) {
        let dw = dst.width() as usize;
        let dst_data = dst.data_mut();
        let dx0 = dst_x as usize;
        let dy0 = dst_y as usize;

        for &px in &self.nonzero {
            let sp = px.rgba;
            let sa = sp[3] as u32;
            let off = ((dy0 + px.dy as usize) * dw + (dx0 + px.dx as usize)) * 4;
            if sa == 255 {
                dst_data[off..off + 4].copy_from_slice(&sp);
            } else {
                let inv_a = 255 - sa;
                dst_data[off] =
                    (sp[0] as u32 + ((dst_data[off] as u32 * inv_a + 127) / 255)).min(255) as u8;
                dst_data[off + 1] = (sp[1] as u32
                    + ((dst_data[off + 1] as u32 * inv_a + 127) / 255))
                    .min(255) as u8;
                dst_data[off + 2] = (sp[2] as u32
                    + ((dst_data[off + 2] as u32 * inv_a + 127) / 255))
                    .min(255) as u8;
                dst_data[off + 3] =
                    (sa + ((dst_data[off + 3] as u32 * inv_a + 127) / 255)).min(255) as u8;
            }
        }
    }
}

pub(in crate::cpu_direct) fn blit_stamped_markers(
    pixmap: &mut Pixmap,
    stamp: &MarkerStamp,
    xs_px: &[f32],
    ys_px: &[f32],
    clip: ClipCtx<'_>,
) {
    let (cx0, cy0, cx1, cy1) = clip.box_px;
    let sw = stamp.pixmap.width() as i32;
    let sh = stamp.pixmap.height() as i32;
    let inner_x0 = (cx0.ceil() as i32).max(0);
    let inner_y0 = (cy0.ceil() as i32).max(0);
    let inner_x1 = (cx1.floor() as i32).min(pixmap.width() as i32);
    let inner_y1 = (cy1.floor() as i32).min(pixmap.height() as i32);
    let outer_x0 = (cx0.floor() as i32) - sw;
    let outer_y0 = (cy0.floor() as i32) - sh;
    let outer_x1 = cx1.ceil() as i32;
    let outer_y1 = cy1.ceil() as i32;
    let paint = PixmapPaint::default();

    for (&px, &py) in xs_px.iter().zip(ys_px.iter()) {
        if !px.is_finite() || !py.is_finite() {
            continue;
        }
        let dst_x = (px - 0.5).round() as i32 - stamp.half;
        let dst_y = (py - 0.5).round() as i32 - stamp.half;
        if dst_x < outer_x0 || dst_x > outer_x1 || dst_y < outer_y0 || dst_y > outer_y1 {
            continue;
        }
        if dst_x >= inner_x0
            && dst_x + sw <= inner_x1
            && dst_y >= inner_y0
            && dst_y + sh <= inner_y1
        {
            stamp.blit_interior_unchecked(pixmap, dst_x, dst_y);
        } else {
            pixmap.draw_pixmap(
                dst_x,
                dst_y,
                stamp.pixmap.as_ref(),
                &paint,
                Transform::identity(),
                Some(clip.mask),
            );
        }
    }
}

/// Coverage-mask marker stamp for fast blitting of uniform-size, per-point colored scatter series.
pub(in crate::cpu_direct) struct TintedMarkerStamp {
    fill_cov: Vec<(u16, u16, u8)>,
    edge_pixels: Vec<StampPixel>,
    dim: i32,
    half: i32,
}

impl TintedMarkerStamp {
    pub(in crate::cpu_direct) fn build(
        shape: MarkerShape,
        size_px: f32,
        edgecolor: Option<Color>,
        edgewidth_px: f32,
        alpha: f32,
    ) -> Option<Self> {
        if shape == MarkerShape::None || !size_px.is_finite() || size_px <= 0.0 || size_px > 64.0 {
            return None;
        }
        let r = 0.5 * size_px;
        let half = (r * 1.3 + edgewidth_px + 2.0).ceil() as i32;
        let dim = (2 * half + 1) as u32;
        let center = half as f32 + 0.5;

        let mut fill_pm = Pixmap::new(dim, dim)?;
        draw_marker_px(
            &mut fill_pm,
            shape,
            (center, center),
            MarkerStyle {
                size_px,
                fill: Color::WHITE,
                edgecolor: None,
                edgewidth_px: if shape.is_stroke_only() {
                    edgewidth_px
                } else {
                    0.0
                },
                alpha: 1.0,
            },
            None,
        );
        let fill_cov: Vec<(u16, u16, u8)> = extract_nonzero_pixels(&fill_pm)
            .into_iter()
            .map(|p| (p.dx, p.dy, p.rgba[3]))
            .collect();

        let edge_pixels = if !shape.is_stroke_only()
            && let Some(ec) = edgecolor
            && edgewidth_px > 0.0
            && (ec.a * alpha) > 0.0
        {
            let mut edge_pm = Pixmap::new(dim, dim)?;
            draw_marker_px(
                &mut edge_pm,
                shape,
                (center, center),
                MarkerStyle {
                    size_px,
                    fill: Color::TRANSPARENT,
                    edgecolor: Some(ec),
                    edgewidth_px,
                    alpha,
                },
                None,
            );
            extract_nonzero_pixels(&edge_pm)
        } else {
            Vec::new()
        };

        Some(Self {
            fill_cov,
            edge_pixels,
            dim: dim as i32,
            half,
        })
    }

    #[inline]
    fn blit_interior_colored(&self, dst: &mut Pixmap, dst_x: i32, dst_y: i32, rgba: [u8; 4]) {
        let dw = dst.width() as usize;
        let dst_data = dst.data_mut();
        let dx0 = dst_x as usize;
        let dy0 = dst_y as usize;
        let [cr, cg, cb, ca] = rgba;
        let ca32 = ca as u32;
        if ca32 > 0 {
            for &(dx, dy, cov) in &self.fill_cov {
                let off = ((dy0 + dy as usize) * dw + (dx0 + dx as usize)) * 4;
                if ca == 255 && cov == 255 {
                    dst_data[off] = cr;
                    dst_data[off + 1] = cg;
                    dst_data[off + 2] = cb;
                    dst_data[off + 3] = 255;
                } else {
                    let sa = (ca32 * (cov as u32) + 127) / 255;
                    if sa == 0 {
                        continue;
                    }
                    let sr = (cr as u32 * sa + 127) / 255;
                    let sg = (cg as u32 * sa + 127) / 255;
                    let sb = (cb as u32 * sa + 127) / 255;
                    let inv_a = 255 - sa;
                    dst_data[off] =
                        (sr + ((dst_data[off] as u32 * inv_a + 127) / 255)).min(255) as u8;
                    dst_data[off + 1] =
                        (sg + ((dst_data[off + 1] as u32 * inv_a + 127) / 255)).min(255) as u8;
                    dst_data[off + 2] =
                        (sb + ((dst_data[off + 2] as u32 * inv_a + 127) / 255)).min(255) as u8;
                    dst_data[off + 3] =
                        (sa + ((dst_data[off + 3] as u32 * inv_a + 127) / 255)).min(255) as u8;
                }
            }
        }
        for &px in &self.edge_pixels {
            let sp = px.rgba;
            let sa = sp[3] as u32;
            let off = ((dy0 + px.dy as usize) * dw + (dx0 + px.dx as usize)) * 4;
            if sa == 255 {
                dst_data[off..off + 4].copy_from_slice(&sp);
            } else {
                let inv_a = 255 - sa;
                dst_data[off] =
                    (sp[0] as u32 + ((dst_data[off] as u32 * inv_a + 127) / 255)).min(255) as u8;
                dst_data[off + 1] = (sp[1] as u32
                    + ((dst_data[off + 1] as u32 * inv_a + 127) / 255))
                    .min(255) as u8;
                dst_data[off + 2] = (sp[2] as u32
                    + ((dst_data[off + 2] as u32 * inv_a + 127) / 255))
                    .min(255) as u8;
                dst_data[off + 3] =
                    (sa + ((dst_data[off + 3] as u32 * inv_a + 127) / 255)).min(255) as u8;
            }
        }
    }

    #[inline]
    fn blit_clipped_colored(
        &self,
        dst: &mut Pixmap,
        mask: &Mask,
        dst_x: i32,
        dst_y: i32,
        rgba: [u8; 4],
    ) {
        let dw = dst.width() as i32;
        let dh = dst.height() as i32;
        let dw_us = dw as usize;
        let mask_data = mask.data();
        let dst_data = dst.data_mut();
        let [cr, cg, cb, ca] = rgba;
        let ca32 = ca as u32;
        if ca32 > 0 {
            for &(dx, dy, cov) in &self.fill_cov {
                let x = dst_x + dx as i32;
                let y = dst_y + dy as i32;
                if x < 0 || y < 0 || x >= dw || y >= dh {
                    continue;
                }
                let pidx = (y as usize) * dw_us + (x as usize);
                let m = mask_data[pidx] as u32;
                if m == 0 {
                    continue;
                }
                let eff_cov = if m == 255 {
                    cov as u32
                } else {
                    (cov as u32 * m + 127) / 255
                };
                let sa = (ca32 * eff_cov + 127) / 255;
                if sa == 0 {
                    continue;
                }
                let off = pidx * 4;
                if sa == 255 {
                    dst_data[off] = cr;
                    dst_data[off + 1] = cg;
                    dst_data[off + 2] = cb;
                    dst_data[off + 3] = 255;
                } else {
                    let sr = (cr as u32 * sa + 127) / 255;
                    let sg = (cg as u32 * sa + 127) / 255;
                    let sb = (cb as u32 * sa + 127) / 255;
                    let inv_a = 255 - sa;
                    dst_data[off] =
                        (sr + ((dst_data[off] as u32 * inv_a + 127) / 255)).min(255) as u8;
                    dst_data[off + 1] =
                        (sg + ((dst_data[off + 1] as u32 * inv_a + 127) / 255)).min(255) as u8;
                    dst_data[off + 2] =
                        (sb + ((dst_data[off + 2] as u32 * inv_a + 127) / 255)).min(255) as u8;
                    dst_data[off + 3] =
                        (sa + ((dst_data[off + 3] as u32 * inv_a + 127) / 255)).min(255) as u8;
                }
            }
        }
        for &px in &self.edge_pixels {
            let x = dst_x + px.dx as i32;
            let y = dst_y + px.dy as i32;
            if x < 0 || y < 0 || x >= dw || y >= dh {
                continue;
            }
            let pidx = (y as usize) * dw_us + (x as usize);
            let m = mask_data[pidx] as u32;
            if m == 0 {
                continue;
            }
            let off = pidx * 4;
            let sp = px.rgba;
            let (sr, sg, sb, sa) = if m == 255 {
                (sp[0] as u32, sp[1] as u32, sp[2] as u32, sp[3] as u32)
            } else {
                (
                    (sp[0] as u32 * m + 127) / 255,
                    (sp[1] as u32 * m + 127) / 255,
                    (sp[2] as u32 * m + 127) / 255,
                    (sp[3] as u32 * m + 127) / 255,
                )
            };
            if sa == 0 {
                continue;
            }
            if sa == 255 {
                dst_data[off] = sr as u8;
                dst_data[off + 1] = sg as u8;
                dst_data[off + 2] = sb as u8;
                dst_data[off + 3] = 255;
            } else {
                let inv_a = 255 - sa;
                dst_data[off] = (sr + ((dst_data[off] as u32 * inv_a + 127) / 255)).min(255) as u8;
                dst_data[off + 1] =
                    (sg + ((dst_data[off + 1] as u32 * inv_a + 127) / 255)).min(255) as u8;
                dst_data[off + 2] =
                    (sb + ((dst_data[off + 2] as u32 * inv_a + 127) / 255)).min(255) as u8;
                dst_data[off + 3] =
                    (sa + ((dst_data[off + 3] as u32 * inv_a + 127) / 255)).min(255) as u8;
            }
        }
    }
}

pub(in crate::cpu_direct) struct TintedColorMap<'a> {
    pub(in crate::cpu_direct) c_vals: &'a [f64],
    pub(in crate::cpu_direct) lut: &'a [[u8; 4]],
    pub(in crate::cpu_direct) color_norm: &'a ColorNorm,
    pub(in crate::cpu_direct) lo: f64,
    pub(in crate::cpu_direct) hi: f64,
}

pub(in crate::cpu_direct) fn blit_tinted_markers(
    pixmap: &mut Pixmap,
    stamp: &TintedMarkerStamp,
    xs_px: &[f32],
    ys_px: &[f32],
    cmap: TintedColorMap<'_>,
    clip: ClipCtx<'_>,
) {
    let TintedColorMap {
        c_vals,
        lut,
        color_norm,
        lo,
        hi,
    } = cmap;
    let (cx0, cy0, cx1, cy1) = clip.box_px;
    let sw = stamp.dim;
    let inner_x0 = (cx0.ceil() as i32).max(0);
    let inner_y0 = (cy0.ceil() as i32).max(0);
    let inner_x1 = (cx1.floor() as i32).min(pixmap.width() as i32);
    let inner_y1 = (cy1.floor() as i32).min(pixmap.height() as i32);
    let outer_x0 = (cx0.floor() as i32) - sw;
    let outer_y0 = (cy0.floor() as i32) - sw;
    let outer_x1 = cx1.ceil() as i32;
    let outer_y1 = cy1.ceil() as i32;
    let max_idx = lut.len().saturating_sub(1);
    let scale_idx = max_idx as f64;
    let linear_inv = if matches!(color_norm, ColorNorm::Linear) {
        let span = hi - lo;
        if span.is_finite() && span.abs() >= 1e-30 {
            Some(scale_idx / span)
        } else {
            Some(0.0)
        }
    } else {
        None
    };

    for ((&px, &py), &cv) in xs_px.iter().zip(ys_px.iter()).zip(c_vals.iter()) {
        if !px.is_finite() || !py.is_finite() || !cv.is_finite() {
            continue;
        }
        let dst_x = (px - 0.5).round() as i32 - stamp.half;
        let dst_y = (py - 0.5).round() as i32 - stamp.half;
        if dst_x < outer_x0 || dst_x > outer_x1 || dst_y < outer_y0 || dst_y > outer_y1 {
            continue;
        }
        let idx = if let Some(inv) = linear_inv {
            if inv == 0.0 {
                max_idx / 2
            } else {
                (((cv - lo) * inv).clamp(0.0, scale_idx).round() as usize).min(max_idx)
            }
        } else {
            ((color_norm.normalize(cv, lo, hi).clamp(0.0, 1.0) * scale_idx).round() as usize)
                .min(max_idx)
        };
        let rgba = lut[idx];
        if dst_x >= inner_x0
            && dst_x + sw <= inner_x1
            && dst_y >= inner_y0
            && dst_y + sw <= inner_y1
        {
            stamp.blit_interior_colored(pixmap, dst_x, dst_y, rgba);
        } else {
            stamp.blit_clipped_colored(pixmap, clip.mask, dst_x, dst_y, rgba);
        }
    }
}
