//! Bit-identical direct scalar anti-aliased hairline rasterizer for opaque contour seams.
//!
//! Replicates `tiny-skia`'s `scan::hairline_aa` fixed-point (`FDot6`/`FDot16`) DDA and `lowp`
//! `u16` `SourceOver` compositing directly onto a horizontal strip slice without per-pixel
//! `RasterPipeline` dispatch, 16-lane packing, `Path` allocation/cloning, or padded strip copies.
//!
//! Valid when `0.0 <= stroke_width <= 1.0`, `Transform::identity()`, `LineCap::Butt`,
//! `BlendMode::SourceOver`, solid color paint, and `img_w, img_h <= 8191` (`!DrawTiler::required`).

use plotato_style::Color;

use super::clip::{
    FRect, IRect, any_bad_ints, blend_scaled_rgba, div255, intersect_segment,
    prepare_hairline_axis, small_scale,
};
use crate::cpu_direct::primitives::to_skia_color;

const FDOT16_HALF: i32 = 1 << 15;
const FIXED_MAX: f32 = 32767.0;

/// Precomputed `tiny-skia` `lowp` premultiplied solid color for hairline stroking.
#[derive(Clone, Copy)]
pub(super) struct HairlineColor {
    sr: u16,
    sg: u16,
    sb: u16,
    sa: u16,
}

impl HairlineColor {
    /// Matches `tiny-skia`'s `treat_as_hairline` coverage modulation + `push_uniform_color`.
    #[inline]
    pub(super) fn new(col: Color, alpha: f32, stroke_width: f32) -> Option<Self> {
        let mut skia_col = to_skia_color(col, alpha);
        if stroke_width > 0.0 && stroke_width < 1.0 {
            let scale = (stroke_width * 256.0) as i32;
            let new_alpha = (255 * scale) >> 8;
            skia_col.apply_opacity(new_alpha as f32 / 255.0);
        }
        if skia_col.alpha() <= 0.0 {
            return None;
        }
        let pm = skia_col.premultiply();
        Some(Self {
            sr: (pm.red() * 255.0 + 0.5) as u16,
            sg: (pm.green() * 255.0 + 0.5) as u16,
            sb: (pm.blue() * 255.0 + 0.5) as u16,
            sa: (pm.alpha() * 255.0 + 0.5) as u16,
        })
    }
}

/// Configuration for creating a [`StripHairlineTarget`].
pub(super) struct StripHairlineParams<'a> {
    pub(super) dst: &'a mut [u8],
    pub(super) mask: &'a [u8],
    pub(super) img_w: usize,
    pub(super) img_h: usize,
    pub(super) sy0: usize,
    pub(super) sy1: usize,
    pub(super) color: HairlineColor,
    pub(super) opaque_x: (usize, usize),
    pub(super) band_contained_in_image: bool,
}

/// Target horizontal strip for direct in-place hairline compositing.
pub(super) struct StripHairlineTarget<'a> {
    dst: &'a mut [u8],
    mask: &'a [u8],
    img_w: u32,
    img_h: u32,
    sy0: u32,
    sy1: u32,
    color: HairlineColor,
    /// Optional X interval `[x0, x1)` where every pixel in `[sy0..sy1)` has `mask == 255`.
    opaque_x: (u32, u32),
    band_contained_in_image: bool,
}

impl<'a> StripHairlineTarget<'a> {
    #[inline]
    pub(super) fn new(p: StripHairlineParams<'a>) -> Self {
        Self {
            dst: p.dst,
            mask: p.mask,
            img_w: p.img_w as u32,
            img_h: p.img_h as u32,
            sy0: p.sy0 as u32,
            sy1: p.sy1 as u32,
            color: p.color,
            opaque_x: (p.opaque_x.0 as u32, p.opaque_x.1 as u32),
            band_contained_in_image: p.band_contained_in_image,
        }
    }

    /// Branchless `lowp` `SourceOver` blend for a pixel known to lie in `[sy0..sy1)` with
    /// `mask == 255`. Exact identity for all `aa in 0..=255` since `div255(v * 0) == 0` and
    /// `div255(v * 255) == v`.
    #[inline(always)]
    fn blend_px_opaque(&mut self, x: u32, y: u32, aa: u8) {
        let c = aa as u16;
        let off = ((y - self.sy0) as usize * self.img_w as usize + x as usize) * 4;
        blend_scaled_rgba(
            &mut self.dst[off..off + 4],
            div255(self.color.sr * c),
            div255(self.color.sg * c),
            div255(self.color.sb * c),
            div255(self.color.sa * c),
        );
    }

    #[inline(always)]
    fn blend_px(&mut self, x: u32, y: u32, aa: u8) {
        if aa == 0 || y < self.sy0 || y >= self.sy1 || x >= self.img_w {
            return;
        }
        if x >= self.opaque_x.0 && x < self.opaque_x.1 {
            self.blend_px_opaque(x, y, aa);
            return;
        }
        let img_w = self.img_w as usize;
        let xu = x as usize;
        let yu = y as usize;
        let mask_a = self.mask[yu * img_w + xu];
        if mask_a == 0 {
            return;
        }
        let (m, c) = (mask_a as u16, aa as u16);
        let off = ((yu - self.sy0 as usize) * img_w + xu) * 4;
        blend_scaled_rgba(
            &mut self.dst[off..off + 4],
            div255(div255(self.color.sr * m) * c),
            div255(div255(self.color.sg * m) * c),
            div255(div255(self.color.sb * m) * c),
            div255(div255(self.color.sa * m) * c),
        );
    }

    #[inline(always)]
    fn blend_px_clipped(&mut self, x: u32, y: u32, aa: u8, clip: Option<IRect>) {
        if let Some(c) = clip {
            let (xi, yi) = (x as i32, y as i32);
            if xi < c.left || xi >= c.right || yi < c.top || yi >= c.bottom {
                return;
            }
        }
        self.blend_px(x, y, aa);
    }

    #[inline(always)]
    fn blit_hline(&mut self, x0: u32, y: u32, count: u32, aa: u8, clip: Option<IRect>) {
        if aa == 0 || count == 0 || y < self.sy0 || y >= self.sy1 {
            return;
        }
        let (mut start, mut end) = (x0, x0.saturating_add(count).min(self.img_w));
        if let Some(c) = clip {
            let yi = y as i32;
            if yi < c.top || yi >= c.bottom {
                return;
            }
            start = start.max(c.left.max(0) as u32);
            end = end.min(c.right.max(0) as u32);
        }
        if start >= end {
            return;
        }
        let img_w = self.img_w as usize;
        let yu = y as usize;
        let row_dst = (yu - self.sy0 as usize) * img_w;
        let row_mask = yu * img_w;
        let c = aa as u16;
        if start >= self.opaque_x.0 && end <= self.opaque_x.1 {
            let (r, g, b, a) = (
                div255(self.color.sr * c),
                div255(self.color.sg * c),
                div255(self.color.sb * c),
                div255(self.color.sa * c),
            );
            for x in start as usize..end as usize {
                let off = (row_dst + x) * 4;
                blend_scaled_rgba(&mut self.dst[off..off + 4], r, g, b, a);
            }
        } else {
            for x in start as usize..end as usize {
                let mask_a = self.mask[row_mask + x];
                if mask_a == 0 {
                    continue;
                }
                let m = mask_a as u16;
                let off = (row_dst + x) * 4;
                blend_scaled_rgba(
                    &mut self.dst[off..off + 4],
                    div255(div255(self.color.sr * m) * c),
                    div255(div255(self.color.sg * m) * c),
                    div255(div255(self.color.sb * m) * c),
                    div255(div255(self.color.sa * m) * c),
                );
            }
        }
    }

    #[inline(always)]
    fn blit_vline(&mut self, x: u32, y0: u32, height: u32, aa: u8, clip: Option<IRect>) {
        if aa == 0 || height == 0 || x >= self.img_w {
            return;
        }
        let mut start = y0.max(self.sy0);
        let mut end = y0.saturating_add(height).min(self.sy1);
        if let Some(c) = clip {
            let xi = x as i32;
            if xi < c.left || xi >= c.right {
                return;
            }
            start = start.max(c.top.max(0) as u32);
            end = end.min(c.bottom.max(0) as u32);
        }
        if start >= end {
            return;
        }
        if x >= self.opaque_x.0 && x < self.opaque_x.1 {
            let c = aa as u16;
            let (r, g, b, a) = (
                div255(self.color.sr * c),
                div255(self.color.sg * c),
                div255(self.color.sb * c),
                div255(self.color.sa * c),
            );
            let img_w = self.img_w as usize;
            let xu = x as usize;
            for y in start..end {
                let off = ((y - self.sy0) as usize * img_w + xu) * 4;
                blend_scaled_rgba(&mut self.dst[off..off + 4], r, g, b, a);
            }
        } else {
            for y in start..end {
                self.blend_px(x, y, aa);
            }
        }
    }

    /// Stroke a closed polygon ring `(pts[0]->pts[1]->...->pts[n-1]->pts[0])` in exact
    /// `tiny-skia` `PathSegment` order.
    #[inline]
    pub(super) fn stroke_closed_poly(&mut self, pts: &[(f32, f32)]) {
        let n = pts.len();
        if n < 2 {
            return;
        }
        let full_clip = IRect {
            left: 0,
            top: 0,
            right: self.img_w as i32,
            bottom: self.img_h as i32,
        };
        let clip_bounds = FRect {
            left: -1.0,
            top: -1.0,
            right: self.img_w as f32 + 1.0,
            bottom: self.img_h as f32 + 1.0,
        };
        let sy0_f = self.sy0 as f32 - 2.0;
        let sy1_f = self.sy1 as f32 + 2.0;
        let mut prev = pts[0];
        for &cur in &pts[1..] {
            if prev.1.max(cur.1) >= sy0_f && prev.1.min(cur.1) <= sy1_f {
                self.stroke_segment(prev, cur, full_clip, clip_bounds);
            }
            prev = cur;
        }
        let first = pts[0];
        if prev.1.max(first.1) >= sy0_f && prev.1.min(first.1) <= sy1_f {
            self.stroke_segment(prev, first, full_clip, clip_bounds);
        }
    }

    #[inline]
    fn stroke_segment(
        &mut self,
        p0: (f32, f32),
        p1: (f32, f32),
        full_clip: IRect,
        clip_bounds: FRect,
    ) {
        let (x0, y0, x1, y1) = if self.band_contained_in_image {
            (
                (p0.0 * 64.0) as i32,
                (p0.1 * 64.0) as i32,
                (p1.0 * 64.0) as i32,
                (p1.1 * 64.0) as i32,
            )
        } else {
            let fixed_bounds = FRect {
                left: -FIXED_MAX,
                top: -FIXED_MAX,
                right: FIXED_MAX,
                bottom: FIXED_MAX,
            };
            let mut pts = [p0, p1];
            if !intersect_segment(&[p0, p1], &fixed_bounds, &mut pts) {
                return;
            }
            let tmp = pts;
            if !intersect_segment(&tmp, &clip_bounds, &mut pts) {
                return;
            }
            (
                (pts[0].0 * 64.0) as i32,
                (pts[0].1 * 64.0) as i32,
                (pts[1].0 * 64.0) as i32,
                (pts[1].1 * 64.0) as i32,
            )
        };

        let left = x0.min(x1);
        let top = y0.min(y1);
        let right = x0.max(x1);
        let bottom = y0.max(y1);
        let ir = IRect {
            left: (left >> 6) - 1,
            top: (top >> 6) - 1,
            right: ((right + 63) >> 6) + 1,
            bottom: ((bottom + 63) >> 6) + 1,
        };
        if ir.left >= ir.right || ir.top >= ir.bottom {
            return;
        }
        let clip_opt = if full_clip.contains(ir) {
            None
        } else {
            let Some(subclip) = ir.intersect(full_clip) else {
                return;
            };
            Some(subclip)
        };
        // Fast check: segment's entire AA footprint strictly inside strip + opaque mask.
        let fast_opaque = clip_opt.is_none()
            && ir.left >= self.opaque_x.0 as i32
            && ir.right <= self.opaque_x.1 as i32
            && ir.top >= self.sy0 as i32
            && ir.bottom <= self.sy1 as i32;
        self.do_anti_hairline(x0, y0, x1, y1, clip_opt, fast_opaque);
    }

    fn do_anti_hairline(
        &mut self,
        mut x0: i32,
        mut y0: i32,
        mut x1: i32,
        mut y1: i32,
        mut clip_opt: Option<IRect>,
        fast_opaque: bool,
    ) {
        if any_bad_ints(x0, y0, x1, y1) {
            return;
        }
        if (x1 - x0).abs() > (511 << 6) || (y1 - y0).abs() > (511 << 6) {
            let hx = (x0 >> 1) + (x1 >> 1);
            let hy = (y0 >> 1) + (y1 >> 1);
            self.do_anti_hairline(x0, y0, hx, hy, clip_opt, fast_opaque);
            self.do_anti_hairline(hx, hy, x1, y1, clip_opt, fast_opaque);
            return;
        }

        if (x1 - x0).abs() > (y1 - y0).abs() {
            if x0 > x1 {
                core::mem::swap(&mut x0, &mut x1);
                core::mem::swap(&mut y0, &mut y1);
            }
            let is_hline = y0 == y1;
            let Some(s) = prepare_hairline_axis(
                x0,
                x1,
                y0,
                y1,
                clip_opt.map(|c| (c.left, c.right, c.top, c.bottom)),
            ) else {
                return;
            };
            if s.clip_cleared {
                clip_opt = None;
            }
            let (mut x, stop_x, mut fstart) = (s.istart, s.istop, s.fstart);
            if is_hline {
                fstart = self.draw_hline_cap(x, fstart, s.scale_start, clip_opt);
                x += 1;
                if s.full_spans > 0 {
                    fstart = self.draw_hline_run(x, x + s.full_spans, fstart, clip_opt);
                }
                if s.scale_stop > 0 {
                    self.draw_hline_cap(stop_x - 1, fstart, s.scale_stop, clip_opt);
                }
            } else if fast_opaque {
                fstart = self.draw_horish_cap_opaque(x, fstart, s.slope, s.scale_start);
                x += 1;
                if s.full_spans > 0 {
                    fstart = self.draw_horish_run_opaque(x, x + s.full_spans, fstart, s.slope);
                }
                if s.scale_stop > 0 {
                    self.draw_horish_cap_opaque(stop_x - 1, fstart, s.slope, s.scale_stop);
                }
            } else {
                fstart = self.draw_horish_cap(x, fstart, s.slope, s.scale_start, clip_opt);
                x += 1;
                if s.full_spans > 0 {
                    fstart = self.draw_horish_run(x, x + s.full_spans, fstart, s.slope, clip_opt);
                }
                if s.scale_stop > 0 {
                    self.draw_horish_cap(stop_x - 1, fstart, s.slope, s.scale_stop, clip_opt);
                }
            }
        } else {
            if y0 > y1 {
                core::mem::swap(&mut x0, &mut x1);
                core::mem::swap(&mut y0, &mut y1);
            }
            let is_vline = x0 == x1;
            if is_vline && y0 == y1 {
                return;
            }
            let Some(s) = prepare_hairline_axis(
                y0,
                y1,
                x0,
                x1,
                clip_opt.map(|c| (c.top, c.bottom, c.left, c.right)),
            ) else {
                return;
            };
            if s.clip_cleared {
                clip_opt = None;
            }
            let (mut y, stop_y, mut fstart) = (s.istart, s.istop, s.fstart);
            if is_vline {
                fstart = self.draw_vline_cap(y, fstart, s.scale_start, clip_opt);
                y += 1;
                if s.full_spans > 0 {
                    fstart = self.draw_vline_run(y, y + s.full_spans, fstart, clip_opt);
                }
                if s.scale_stop > 0 {
                    self.draw_vline_cap(stop_y - 1, fstart, s.scale_stop, clip_opt);
                }
            } else if fast_opaque {
                fstart = self.draw_vertish_cap_opaque(y, fstart, s.slope, s.scale_start);
                y += 1;
                if s.full_spans > 0 {
                    fstart = self.draw_vertish_run_opaque(y, y + s.full_spans, fstart, s.slope);
                }
                if s.scale_stop > 0 {
                    self.draw_vertish_cap_opaque(stop_y - 1, fstart, s.slope, s.scale_stop);
                }
            } else {
                fstart = self.draw_vertish_cap(y, fstart, s.slope, s.scale_start, clip_opt);
                y += 1;
                if s.full_spans > 0 {
                    fstart = self.draw_vertish_run(y, y + s.full_spans, fstart, s.slope, clip_opt);
                }
                if s.scale_stop > 0 {
                    self.draw_vertish_cap(stop_y - 1, fstart, s.slope, s.scale_stop, clip_opt);
                }
            }
        }
    }

    #[inline(always)]
    fn draw_hline_cap(&mut self, x: u32, mut fy: i32, mod64: i32, clip: Option<IRect>) -> i32 {
        fy += FDOT16_HALF;
        fy = fy.max(0);
        let y = (fy >> 16) as u32;
        let a = ((fy >> 8) & 0xFF) as u8;
        let ma = small_scale(a, mod64);
        if ma != 0 {
            self.blend_px_clipped(x, y, ma, clip);
        }
        let ma_up = small_scale(255 - a, mod64);
        if ma_up != 0
            && let Some(uy) = y.checked_sub(1)
        {
            self.blend_px_clipped(x, uy, ma_up, clip);
        }
        fy - FDOT16_HALF
    }

    #[inline(always)]
    fn draw_hline_run(&mut self, x: u32, stop_x: u32, mut fy: i32, clip: Option<IRect>) -> i32 {
        let count = stop_x.saturating_sub(x);
        if count == 0 {
            return fy;
        }
        fy += FDOT16_HALF;
        fy = fy.max(0);
        let y = (fy >> 16) as u32;
        let a = ((fy >> 8) & 0xFF) as u8;
        if a != 0 {
            self.blit_hline(x, y, count, a, clip);
        }
        let a_up = 255 - a;
        if a_up != 0
            && let Some(uy) = y.checked_sub(1)
        {
            self.blit_hline(x, uy, count, a_up, clip);
        }
        fy - FDOT16_HALF
    }

    #[inline(always)]
    fn draw_horish_cap_opaque(&mut self, x: u32, mut fy: i32, dy: i32, mod64: i32) -> i32 {
        fy += FDOT16_HALF;
        fy = fy.max(0);
        let lower_y = (fy >> 16) as u32;
        let a = ((fy >> 8) & 0xFF) as u8;
        let y0 = lower_y.max(1) - 1;
        self.blend_px_opaque(x, y0, small_scale(255 - a, mod64));
        self.blend_px_opaque(x, y0 + 1, small_scale(a, mod64));
        fy + dy - FDOT16_HALF
    }

    #[inline(always)]
    fn draw_horish_run_opaque(&mut self, mut x: u32, stop_x: u32, mut fy: i32, dy: i32) -> i32 {
        fy += FDOT16_HALF;
        while x < stop_x {
            fy = fy.max(0);
            let lower_y = (fy >> 16) as u32;
            let a = ((fy >> 8) & 0xFF) as u8;
            let y0 = lower_y.max(1) - 1;
            self.blend_px_opaque(x, y0, 255 - a);
            self.blend_px_opaque(x, y0 + 1, a);
            fy += dy;
            x += 1;
        }
        fy - FDOT16_HALF
    }

    #[inline(always)]
    fn draw_horish_cap(
        &mut self,
        x: u32,
        mut fy: i32,
        dy: i32,
        mod64: i32,
        clip: Option<IRect>,
    ) -> i32 {
        fy += FDOT16_HALF;
        fy = fy.max(0);
        let lower_y = (fy >> 16) as u32;
        let a = ((fy >> 8) & 0xFF) as u8;
        let y0 = lower_y.max(1) - 1;
        self.blend_px_clipped(x, y0, small_scale(255 - a, mod64), clip);
        self.blend_px_clipped(x, y0 + 1, small_scale(a, mod64), clip);
        fy + dy - FDOT16_HALF
    }

    #[inline(always)]
    fn draw_horish_run(
        &mut self,
        mut x: u32,
        stop_x: u32,
        mut fy: i32,
        dy: i32,
        clip: Option<IRect>,
    ) -> i32 {
        fy += FDOT16_HALF;
        while x < stop_x {
            fy = fy.max(0);
            let lower_y = (fy >> 16) as u32;
            let a = ((fy >> 8) & 0xFF) as u8;
            let y0 = lower_y.max(1) - 1;
            self.blend_px_clipped(x, y0, 255 - a, clip);
            self.blend_px_clipped(x, y0 + 1, a, clip);
            fy += dy;
            x += 1;
        }
        fy - FDOT16_HALF
    }

    #[inline(always)]
    fn draw_vline_cap(&mut self, y: u32, mut fx: i32, mod64: i32, clip: Option<IRect>) -> i32 {
        fx += FDOT16_HALF;
        fx = fx.max(0);
        let x = (fx >> 16) as u32;
        let a = ((fx >> 8) & 0xFF) as u8;
        let ma = small_scale(a, mod64);
        if ma != 0 {
            self.blend_px_clipped(x, y, ma, clip);
        }
        let ma_left = small_scale(255 - a, mod64);
        if ma_left != 0 {
            self.blend_px_clipped(x.max(1) - 1, y, ma_left, clip);
        }
        fx - FDOT16_HALF
    }

    #[inline(always)]
    fn draw_vline_run(&mut self, y: u32, stop_y: u32, mut fx: i32, clip: Option<IRect>) -> i32 {
        let height = stop_y.saturating_sub(y);
        if height == 0 {
            return fx;
        }
        fx += FDOT16_HALF;
        fx = fx.max(0);
        let x = (fx >> 16) as u32;
        let a = ((fx >> 8) & 0xFF) as u8;
        if a != 0 {
            self.blit_vline(x, y, height, a, clip);
        }
        let a_left = 255 - a;
        if a_left != 0 {
            self.blit_vline(x.max(1) - 1, y, height, a_left, clip);
        }
        fx - FDOT16_HALF
    }

    #[inline(always)]
    fn draw_vertish_cap_opaque(&mut self, y: u32, mut fx: i32, dx: i32, mod64: i32) -> i32 {
        fx += FDOT16_HALF;
        fx = fx.max(0);
        let x = (fx >> 16) as u32;
        let a = ((fx >> 8) & 0xFF) as u8;
        let x0 = x.max(1) - 1;
        self.blend_px_opaque(x0, y, small_scale(255 - a, mod64));
        self.blend_px_opaque(x0 + 1, y, small_scale(a, mod64));
        fx + dx - FDOT16_HALF
    }

    #[inline(always)]
    fn draw_vertish_run_opaque(&mut self, mut y: u32, stop_y: u32, mut fx: i32, dx: i32) -> i32 {
        fx += FDOT16_HALF;
        while y < stop_y {
            fx = fx.max(0);
            let x = (fx >> 16) as u32;
            let a = ((fx >> 8) & 0xFF) as u8;
            let x0 = x.max(1) - 1;
            self.blend_px_opaque(x0, y, 255 - a);
            self.blend_px_opaque(x0 + 1, y, a);
            fx += dx;
            y += 1;
        }
        fx - FDOT16_HALF
    }

    #[inline(always)]
    fn draw_vertish_cap(
        &mut self,
        y: u32,
        mut fx: i32,
        dx: i32,
        mod64: i32,
        clip: Option<IRect>,
    ) -> i32 {
        fx += FDOT16_HALF;
        fx = fx.max(0);
        let x = (fx >> 16) as u32;
        let a = ((fx >> 8) & 0xFF) as u8;
        let x0 = x.max(1) - 1;
        self.blend_px_clipped(x0, y, small_scale(255 - a, mod64), clip);
        self.blend_px_clipped(x0 + 1, y, small_scale(a, mod64), clip);
        fx + dx - FDOT16_HALF
    }

    #[inline(always)]
    fn draw_vertish_run(
        &mut self,
        mut y: u32,
        stop_y: u32,
        mut fx: i32,
        dx: i32,
        clip: Option<IRect>,
    ) -> i32 {
        fx += FDOT16_HALF;
        if y < self.sy0 && stop_y > self.sy0 {
            let skip = self.sy0 - y;
            fx = fx.wrapping_add(dx.wrapping_mul(skip as i32));
            y = self.sy0;
        }
        let end_y = stop_y.min(self.sy1);
        let saved_rem = stop_y.saturating_sub(end_y);
        while y < end_y {
            fx = fx.max(0);
            let x = (fx >> 16) as u32;
            let a = ((fx >> 8) & 0xFF) as u8;
            let x0 = x.max(1) - 1;
            self.blend_px_clipped(x0, y, 255 - a, clip);
            self.blend_px_clipped(x0 + 1, y, a, clip);
            fx += dx;
            y += 1;
        }
        if saved_rem > 0 {
            fx = fx.wrapping_add(dx.wrapping_mul(saved_rem as i32));
        }
        fx - FDOT16_HALF
    }
}
