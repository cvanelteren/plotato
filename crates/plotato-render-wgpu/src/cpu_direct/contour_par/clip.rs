//! Shared fixed-point/geometry clipping and `lowp` arithmetic helpers for direct contour
//! scanline fill and anti-aliased hairline rasterizers.
//!
//! Mirrors `tiny-skia`'s `line_clipper` and `lowp::div255` bit-for-bit.

const SCALAR_NEARLY_ZERO: f32 = 1.0 / 4096.0;

#[derive(Clone, Copy)]
pub(super) struct FRect {
    pub(super) left: f32,
    pub(super) top: f32,
    pub(super) right: f32,
    pub(super) bottom: f32,
}

#[derive(Clone, Copy)]
pub(super) struct IRect {
    pub(super) left: i32,
    pub(super) top: i32,
    pub(super) right: i32,
    pub(super) bottom: i32,
}

impl IRect {
    #[inline]
    pub(super) fn intersect(self, other: Self) -> Option<Self> {
        let left = self.left.max(other.left);
        let top = self.top.max(other.top);
        let right = self.right.min(other.right);
        let bottom = self.bottom.min(other.bottom);
        (left < right && top < bottom).then_some(Self {
            left,
            top,
            right,
            bottom,
        })
    }

    #[inline]
    pub(super) fn contains(self, other: Self) -> bool {
        self.left <= other.left
            && self.top <= other.top
            && self.right >= other.right
            && self.bottom >= other.bottom
    }
}

/// Exact replica of `tiny-skia::pipeline::lowp::div255`.
#[inline(always)]
pub(super) fn div255(v: u16) -> u16 {
    (v + 255) >> 8
}

#[inline(always)]
pub(super) fn blend_scaled_rgba(px: &mut [u8], r: u16, g: u16, b: u16, a: u16) {
    let inv_a = 255 - a;
    px[0] = (r + div255(px[0] as u16 * inv_a)) as u8;
    px[1] = (g + div255(px[1] as u16 * inv_a)) as u8;
    px[2] = (b + div255(px[2] as u16 * inv_a)) as u8;
    px[3] = (a + div255(px[3] as u16 * inv_a)) as u8;
}

#[inline(always)]
pub(super) fn small_scale(value: u8, dot6: i32) -> u8 {
    ((value as i32 * dot6) >> 6) as u8
}

#[inline(always)]
pub(super) fn any_bad_ints(a: i32, b: i32, c: i32, d: i32) -> bool {
    a == i32::MIN || b == i32::MIN || c == i32::MIN || d == i32::MIN
}

#[inline(always)]
pub(super) fn contribution_64(ordinate: i32) -> i32 {
    ((ordinate - 1) & 63) + 1
}

pub(super) struct HairlineAxisSetup {
    pub(super) istart: u32,
    pub(super) istop: u32,
    pub(super) fstart: i32,
    pub(super) slope: i32,
    pub(super) scale_start: i32,
    pub(super) scale_stop: i32,
    pub(super) full_spans: u32,
    pub(super) clip_cleared: bool,
}

#[inline(always)]
pub(super) fn prepare_hairline_axis(
    maj0: i32,
    maj1: i32,
    min0: i32,
    min1: i32,
    clip: Option<(i32, i32, i32, i32)>,
) -> Option<HairlineAxisSetup> {
    const FDOT16_ONE: i32 = 1 << 16;
    const FDOT16_HALF: i32 = 1 << 15;

    let mut istart = maj0 >> 6;
    let mut istop = (maj1 + 63) >> 6;
    let mut fstart = min0.wrapping_shl(10);
    let slope = if min0 == min1 {
        0
    } else {
        let s = (min1 - min0).wrapping_shl(16) / (maj1 - maj0);
        fstart += (s * (32 - (maj0 & 63)) + 32) >> 6;
        s
    };
    let (mut scale_start, mut scale_stop) = if istop - istart == 1 {
        (maj1 - maj0, 0)
    } else {
        (64 - (maj0 & 63), maj1 & 63)
    };
    let mut clip_cleared = false;
    if let Some((c_maj_lo, c_maj_hi, c_min_lo, c_min_hi)) = clip {
        if istart >= c_maj_hi || istop <= c_maj_lo {
            return None;
        }
        if istart < c_maj_lo {
            fstart += slope * (c_maj_lo - istart);
            istart = c_maj_lo;
            if istop - istart == 1 {
                scale_start = contribution_64(maj1);
                scale_stop = 0;
            } else {
                scale_start = 64;
            }
        }
        if istop > c_maj_hi {
            istop = c_maj_hi;
            scale_stop = 0;
        }
        if istart >= istop {
            return None;
        }
        let (mut lo, mut hi) = if slope >= 0 {
            (
                (fstart - FDOT16_HALF) >> 16,
                (fstart + (istop - istart - 1) * slope + FDOT16_HALF + FDOT16_ONE - 1) >> 16,
            )
        } else {
            (
                (fstart + (istop - istart - 1) * slope - FDOT16_HALF) >> 16,
                (fstart + FDOT16_HALF + FDOT16_ONE - 1) >> 16,
            )
        };
        lo -= 1;
        hi += 1;
        if lo >= c_min_hi || hi <= c_min_lo {
            return None;
        }
        if c_min_lo <= lo && c_min_hi >= hi {
            clip_cleared = true;
        }
    }
    if istart < 0 || istop < 0 {
        return None;
    }
    let istart_u = istart as u32;
    let istop_u = istop as u32;
    let full_spans = istop_u - (istart_u + 1) - u32::from(scale_stop > 0);
    Some(HairlineAxisSetup {
        istart: istart_u,
        istop: istop_u,
        fstart,
        slope,
        scale_start,
        scale_stop,
        full_spans,
        clip_cleared,
    })
}

#[inline]
fn pin_unsorted_f64(value: f64, mut limit0: f64, mut limit1: f64) -> f64 {
    if limit1 < limit0 {
        core::mem::swap(&mut limit0, &mut limit1);
    }
    value.clamp(limit0, limit1)
}

#[inline]
fn pin_unsorted_f32(value: f32, mut limit0: f32, mut limit1: f32) -> f32 {
    if limit1 < limit0 {
        core::mem::swap(&mut limit0, &mut limit1);
    }
    value.clamp(limit0, limit1)
}

#[inline]
fn sect_with_horizontal(src: &[(f32, f32); 2], y: f32) -> f32 {
    let dy = src[1].1 - src[0].1;
    if dy.abs() <= SCALAR_NEARLY_ZERO {
        (src[0].0 + src[1].0) * 0.5
    } else {
        let x0 = f64::from(src[0].0);
        let y0 = f64::from(src[0].1);
        let x1 = f64::from(src[1].0);
        let y1 = f64::from(src[1].1);
        let result = x0 + (f64::from(y) - y0) * (x1 - x0) / (y1 - y0);
        pin_unsorted_f64(result, x0, x1) as f32
    }
}

#[inline]
fn sect_with_vertical(src: &[(f32, f32); 2], x: f32) -> f32 {
    let dx = src[1].0 - src[0].0;
    if dx.abs() <= SCALAR_NEARLY_ZERO {
        (src[0].1 + src[1].1) * 0.5
    } else {
        let x0 = f64::from(src[0].0);
        let y0 = f64::from(src[0].1);
        let x1 = f64::from(src[1].0);
        let y1 = f64::from(src[1].1);
        (y0 + (f64::from(x) - x0) * (y1 - y0) / (x1 - x0)) as f32
    }
}

#[inline]
fn sect_clamp_with_vertical(src: &[(f32, f32); 2], x: f32) -> f32 {
    pin_unsorted_f32(sect_with_vertical(src, x), src[0].1, src[1].1)
}

#[inline]
fn nested_lt(a: f32, b: f32, dim: f32) -> bool {
    a <= b && (a < b || dim > 0.0)
}

/// Exact replica of `tiny-skia::line_clipper::intersect`.
#[inline]
pub(super) fn intersect_segment(
    src: &[(f32, f32); 2],
    clip: &FRect,
    dst: &mut [(f32, f32); 2],
) -> bool {
    let b_left = src[0].0.min(src[1].0);
    let b_top = src[0].1.min(src[1].1);
    let b_right = src[0].0.max(src[1].0);
    let b_bottom = src[0].1.max(src[1].1);
    if b_left.is_finite() && b_top.is_finite() && b_right.is_finite() && b_bottom.is_finite() {
        if clip.left <= b_left
            && clip.top <= b_top
            && clip.right >= b_right
            && clip.bottom >= b_bottom
        {
            *dst = *src;
            return true;
        }
        let bw = b_right - b_left;
        let bh = b_bottom - b_top;
        if nested_lt(b_right, clip.left, bw)
            || nested_lt(clip.right, b_left, bw)
            || nested_lt(b_bottom, clip.top, bh)
            || nested_lt(clip.bottom, b_top, bh)
        {
            return false;
        }
    }

    let (idx0, idx1) = if src[0].1 < src[1].1 { (0, 1) } else { (1, 0) };
    let mut tmp = *src;
    if tmp[idx0].1 < clip.top {
        tmp[idx0] = (sect_with_horizontal(src, clip.top), clip.top);
    }
    if tmp[idx1].1 > clip.bottom {
        tmp[idx1] = (sect_with_horizontal(src, clip.bottom), clip.bottom);
    }

    let (idx0, idx1) = if tmp[0].0 < tmp[1].0 { (0, 1) } else { (1, 0) };
    if (tmp[idx1].0 <= clip.left || tmp[idx0].0 >= clip.right)
        && (tmp[0].0 != tmp[1].0 || tmp[0].0 < clip.left || tmp[0].0 > clip.right)
    {
        return false;
    }
    if tmp[idx0].0 < clip.left {
        tmp[idx0] = (clip.left, sect_with_vertical(src, clip.left));
    }
    if tmp[idx1].0 > clip.right {
        tmp[idx1] = (clip.right, sect_with_vertical(src, clip.right));
    }
    *dst = tmp;
    true
}

/// Exact replica of `tiny-skia::line_clipper::clip` against `[0..img_w] × [0..img_h]`.
pub(super) fn clip_line_to_image(
    p0: (f32, f32),
    p1: (f32, f32),
    img_w: f32,
    img_h: f32,
    out: &mut [(f32, f32); 4],
) -> usize {
    let src = [p0, p1];
    let (idx0, idx1) = if src[0].1 < src[1].1 { (0, 1) } else { (1, 0) };
    if src[idx1].1 <= 0.0 || src[idx0].1 >= img_h {
        return 0;
    }
    let mut tmp = src;
    if src[idx0].1 < 0.0 {
        tmp[idx0] = (sect_with_horizontal(&src, 0.0), 0.0);
    }
    if tmp[idx1].1 > img_h {
        tmp[idx1] = (sect_with_horizontal(&src, img_h), img_h);
    }

    let (x_idx0, x_idx1, mut reverse) = if src[0].0 < src[1].0 {
        (0, 1, false)
    } else {
        (1, 0, true)
    };
    let mut storage = [(0.0_f32, 0.0_f32); 4];
    let (res_slice, line_count): (&[(f32, f32)], usize) = if tmp[x_idx1].0 <= 0.0 {
        tmp[0].0 = 0.0;
        tmp[1].0 = 0.0;
        reverse = false;
        (&tmp, 1)
    } else if tmp[x_idx0].0 >= img_w {
        tmp[0].0 = img_w;
        tmp[1].0 = img_w;
        reverse = false;
        (&tmp, 1)
    } else {
        let mut offset = 0usize;
        if tmp[x_idx0].0 < 0.0 {
            storage[offset] = (0.0, tmp[x_idx0].1);
            offset += 1;
            storage[offset] = (0.0, sect_clamp_with_vertical(&tmp, 0.0));
        } else {
            storage[offset] = tmp[x_idx0];
        }
        offset += 1;
        if tmp[x_idx1].0 > img_w {
            storage[offset] = (img_w, sect_clamp_with_vertical(&tmp, img_w));
            offset += 1;
            storage[offset] = (img_w, tmp[x_idx1].1);
        } else {
            storage[offset] = tmp[x_idx1];
        }
        (&storage, offset)
    };

    let len = line_count + 1;
    if reverse {
        for i in 0..len {
            out[line_count - i] = res_slice[i];
        }
    } else {
        out[..len].copy_from_slice(&res_slice[..len]);
    }
    len
}
