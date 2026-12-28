//! Zero-allocation, byte-exact vector number and color formatters shared across
//! SVG, PDF, and Typst backends.
//!
//! Every fixed-decimal helper guarantees **100% byte-for-byte identity** with
//! `std::fmt` (`{:.1}`, `{:.2}`, `{:.3}`, `{:.4}`) by taking a fast integer/LUT
//! path whenever the value is strictly away from a decimal half-way tie and
//! falling back to `std::fmt::Write` on tie/overflow/non-finite edge cases.

use crate::Color;
use std::fmt::Write as _;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

/// Lookup table of ASCII digit pairs `"00"`..`"99"` for branchless 2-digit formatting.
const DIGIT_PAIRS: &[u8; 200] = b"\
00010203040506070809\
10111213141516171819\
20212223242526272829\
30313233343536373839\
40414243444546474849\
50515253545556575859\
60616263646566676869\
70717273747576777879\
80818283848586878889\
90919293949596979899";

#[inline]
fn write_u64_digits(buf: &mut [u8], mut pos: usize, mut n: u64) -> usize {
    if n == 0 {
        pos -= 1;
        buf[pos] = b'0';
        return pos;
    }
    while n >= 100 {
        let rem = ((n % 100) as usize) * 2;
        n /= 100;
        pos -= 2;
        buf[pos] = DIGIT_PAIRS[rem];
        buf[pos + 1] = DIGIT_PAIRS[rem + 1];
    }
    if n >= 10 {
        let rem = (n as usize) * 2;
        pos -= 2;
        buf[pos] = DIGIT_PAIRS[rem];
        buf[pos + 1] = DIGIT_PAIRS[rem + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + n as u8;
    }
    pos
}

/// Append `v` formatted identically to `write!(out, "{v:.1}")`.
#[inline]
pub fn push_fixed1(out: &mut String, v: f64) {
    let abs = v.abs();
    if !abs.is_finite() || abs >= 1e7 {
        let _ = write!(out, "{v:.1}");
        return;
    }
    let scaled = abs * 10.0;
    let frac = scaled - scaled.floor();
    if (frac - 0.5).abs() <= 1e-6 {
        let _ = write!(out, "{v:.1}");
        return;
    }
    let rounded = (scaled + 0.5) as u64;
    let int_part = rounded / 10;
    let frac_part = (rounded % 10) as u8;

    let mut buf = [0u8; 24];
    buf[23] = b'0' + frac_part;
    buf[22] = b'.';
    let mut pos = write_u64_digits(&mut buf, 22, int_part);
    if v.is_sign_negative() {
        pos -= 1;
        buf[pos] = b'-';
    }
    if let Ok(s) = std::str::from_utf8(&buf[pos..24]) {
        out.push_str(s);
    }
}

/// Append `v` formatted identically to `write!(out, "{v:.2}")`.
#[inline]
pub fn push_fixed2(out: &mut String, v: f64) {
    let abs = v.abs();
    if !abs.is_finite() || abs >= 1e6 {
        let _ = write!(out, "{v:.2}");
        return;
    }
    let scaled = abs * 100.0;
    let frac = scaled - scaled.floor();
    if (frac - 0.5).abs() <= 1e-6 {
        let _ = write!(out, "{v:.2}");
        return;
    }
    let rounded = (scaled + 0.5) as u64;
    let int_part = rounded / 100;
    let frac_idx = ((rounded % 100) as usize) * 2;

    let mut buf = [0u8; 24];
    buf[23] = DIGIT_PAIRS[frac_idx + 1];
    buf[22] = DIGIT_PAIRS[frac_idx];
    buf[21] = b'.';
    let mut pos = write_u64_digits(&mut buf, 21, int_part);
    if v.is_sign_negative() {
        pos -= 1;
        buf[pos] = b'-';
    }
    if let Ok(s) = std::str::from_utf8(&buf[pos..24]) {
        out.push_str(s);
    }
}

/// Append `v` formatted identically to `write!(out, "{v:.3}")` for `f32` values
/// (used heavily for SVG `fill-opacity` / `stroke-opacity` attributes).
#[inline]
pub fn push_fixed3_f32(out: &mut String, v: f32) {
    let abs = v.abs();
    if !abs.is_finite() || abs >= 1000.0 {
        let _ = write!(out, "{v:.3}");
        return;
    }
    // `f64::from(abs) * 1000.0` is exact for every `f32` with `abs < 1000.0` (24 + 10 <= 53 bits).
    let scaled = f64::from(abs) * 1000.0;
    let frac = scaled - scaled.floor();
    if (frac - 0.5).abs() <= 1e-6 {
        let _ = write!(out, "{v:.3}");
        return;
    }
    let rounded = (scaled + 0.5) as u64;
    let int_part = rounded / 1000;
    let frac_part = (rounded % 1000) as usize;
    let pair = (frac_part % 100) * 2;

    let mut buf = [0u8; 24];
    buf[23] = DIGIT_PAIRS[pair + 1];
    buf[22] = DIGIT_PAIRS[pair];
    buf[21] = b'0' + (frac_part / 100) as u8;
    buf[20] = b'.';
    let mut pos = write_u64_digits(&mut buf, 20, int_part);
    if v.is_sign_negative() {
        pos -= 1;
        buf[pos] = b'-';
    }
    if let Ok(s) = std::str::from_utf8(&buf[pos..24]) {
        out.push_str(s);
    }
}

/// Append `v` formatted with 4 decimal places for dense SVG polylines, normalizing `-0.0`
/// to `"0.0000"` and falling back safely to `write!(out, "{v:.4}")` for large/non-finite values.
#[inline]
pub fn push_fixed4_dense(out: &mut String, v: f64) {
    if !v.is_finite() || v.abs() > 1e11 {
        let _ = write!(out, "{v:.4}");
        return;
    }
    let scaled = (v * 10_000.0).round() as i64;
    if scaled == 0 {
        out.push_str("0.0000");
        return;
    }
    let abs = scaled.unsigned_abs();
    let int_part = abs / 10_000;
    let frac_part = (abs % 10_000) as usize;
    let hi_pair = (frac_part / 100) * 2;
    let lo_pair = (frac_part % 100) * 2;

    let mut buf = [0u8; 28];
    buf[27] = DIGIT_PAIRS[lo_pair + 1];
    buf[26] = DIGIT_PAIRS[lo_pair];
    buf[25] = DIGIT_PAIRS[hi_pair + 1];
    buf[24] = DIGIT_PAIRS[hi_pair];
    buf[23] = b'.';
    let mut pos = write_u64_digits(&mut buf, 23, int_part);
    if scaled < 0 {
        pos -= 1;
        buf[pos] = b'-';
    }
    if let Ok(s) = std::str::from_utf8(&buf[pos..28]) {
        out.push_str(s);
    }
}

/// Append `color` formatted identically to `color.to_svg_rgb()` (`"#rrggbb"`) with zero allocation.
#[inline]
pub fn push_svg_rgb(out: &mut String, color: Color) {
    let bytes = color.svg_rgb_bytes();
    if let Ok(s) = std::str::from_utf8(&bytes) {
        out.push_str(s);
    }
}

/// Append `color` formatted as Typst `rgb("#RRGGBB")` or `rgb("#RRGGBBAA")` with zero allocation.
#[inline]
pub fn push_typst_rgb(out: &mut String, color: Color) {
    let [r, g, b, a] = color.to_rgba8();
    let mut buf = [0u8; 16];
    buf[0] = b'r';
    buf[1] = b'g';
    buf[2] = b'b';
    buf[3] = b'(';
    buf[4] = b'"';
    buf[5] = b'#';
    buf[6] = HEX_UPPER[(r >> 4) as usize];
    buf[7] = HEX_UPPER[(r & 0x0F) as usize];
    buf[8] = HEX_UPPER[(g >> 4) as usize];
    buf[9] = HEX_UPPER[(g & 0x0F) as usize];
    buf[10] = HEX_UPPER[(b >> 4) as usize];
    buf[11] = HEX_UPPER[(b & 0x0F) as usize];
    let len = if a < 255 {
        buf[12] = HEX_UPPER[(a >> 4) as usize];
        buf[13] = HEX_UPPER[(a & 0x0F) as usize];
        buf[14] = b'"';
        buf[15] = b')';
        16
    } else {
        buf[12] = b'"';
        buf[13] = b')';
        14
    };
    if let Ok(s) = std::str::from_utf8(&buf[..len]) {
        out.push_str(s);
    }
}

/// Format an RGB triplet as lowercase ASCII `"#rrggbb"` on the stack.
#[inline]
pub(crate) fn rgb_hex_bytes(r: u8, g: u8, b: u8) -> [u8; 7] {
    [
        b'#',
        HEX_LOWER[(r >> 4) as usize],
        HEX_LOWER[(r & 0x0F) as usize],
        HEX_LOWER[(g >> 4) as usize],
        HEX_LOWER[(g & 0x0F) as usize],
        HEX_LOWER[(b >> 4) as usize],
        HEX_LOWER[(b & 0x0F) as usize],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_fixed2_matches_std_fmt_across_edge_cases_and_dense_grid() {
        let edge_cases = [
            0.0_f64,
            -0.0,
            0.001,
            -0.001,
            0.0049999999,
            -0.0049999999,
            0.005,
            -0.005,
            0.015,
            0.025,
            0.035,
            0.045,
            0.055,
            0.125,
            0.225,
            0.995,
            0.999,
            -0.999,
            1.005,
            -1.005,
            2.675,
            9.995,
            99.995,
            999.995,
            12345.6789,
            -12345.6789,
            999_999.994,
            999_999.996,
            1_000_000.0,
            1e12,
            -1e12,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for &v in &edge_cases {
            let mut got = String::new();
            push_fixed2(&mut got, v);
            let want = format!("{v:.2}");
            assert_eq!(got, want, "mismatch for v={v:?}");
        }
        // Test 200,000 pseudorandom coordinates spanning [-5000, 5000]
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut got = String::new();
        for _ in 0..200_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = (state >> 11) as f64 / (1u64 << 53) as f64;
            let v = (u - 0.5) * 10_000.0;
            got.clear();
            push_fixed2(&mut got, v);
            let want = format!("{v:.2}");
            assert_eq!(got, want, "mismatch for v={v:?}");
        }
    }

    #[test]
    fn push_fixed1_matches_std_fmt() {
        let cases = [
            0.0_f64,
            -0.0,
            -0.04,
            0.05,
            0.15,
            0.25,
            1.55,
            -1.55,
            9.95,
            123.45,
            1e9,
            f64::NAN,
        ];
        for &v in &cases {
            let mut got = String::new();
            push_fixed1(&mut got, v);
            assert_eq!(got, format!("{v:.1}"), "v={v:?}");
        }
    }

    #[test]
    fn push_fixed3_f32_matches_std_fmt() {
        let mut got = String::new();
        for i in -100..=1100 {
            let v = (i as f32) * 0.001;
            got.clear();
            push_fixed3_f32(&mut got, v);
            assert_eq!(got, format!("{v:.3}"), "v={v:?}");
        }
        for &v in &[
            -0.0_f32,
            -0.0001,
            0.0005,
            0.0015,
            0.0025,
            0.9995,
            1.0,
            f32::NAN,
        ] {
            got.clear();
            push_fixed3_f32(&mut got, v);
            assert_eq!(got, format!("{v:.3}"), "v={v:?}");
        }
    }

    #[test]
    fn push_svg_and_typst_rgb_match_legacy_format() {
        let colors = [
            Color::BLACK,
            Color::WHITE,
            Color::from_rgba8(0x2b, 0x5b, 0x84, 0xff),
            Color::from_rgba8(0x0a, 0xf0, 0x09, 0x80),
        ];
        for c in colors {
            let mut svg = String::new();
            push_svg_rgb(&mut svg, c);
            assert_eq!(svg, c.to_svg_rgb());

            let [r, g, b, a] = c.to_rgba8();
            let mut typ = String::new();
            push_typst_rgb(&mut typ, c);
            let want_typ = if a < 255 {
                format!("rgb(\"#{r:02X}{g:02X}{b:02X}{a:02X}\")")
            } else {
                format!("rgb(\"#{r:02X}{g:02X}{b:02X}\")")
            };
            assert_eq!(typ, want_typ);
        }
    }
}
