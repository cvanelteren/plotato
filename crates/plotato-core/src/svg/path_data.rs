//! SVG 2D affine transforms, path `d="..."` command parsing, and basic shape-to-path builders.

use crate::display_list::PathSeg;
use std::f64::consts::PI;

/// Cubic Bezier kappa constant `4/3 * (sqrt(2) - 1)` for quarter-circle approximation.
const KAPPA: f64 = 0.552_284_749_830_793_6;

/// 2D affine transform `[a c e; b d f; 0 0 1]` mapping `(x, y)` to `(a*x + c*y + e, b*x + d*y + f)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Affine2D {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub e: f64,
    pub f: f64,
}

impl Default for Affine2D {
    fn default() -> Self {
        Self::identity()
    }
}

impl Affine2D {
    pub const fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: 0.0,
            f: 0.0,
        }
    }

    pub const fn translate(tx: f64, ty: f64) -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: tx,
            f: ty,
        }
    }

    pub const fn scale(sx: f64, sy: f64) -> Self {
        Self {
            a: sx,
            b: 0.0,
            c: 0.0,
            d: sy,
            e: 0.0,
            f: 0.0,
        }
    }

    pub fn rotate_deg(deg: f64) -> Self {
        let rad = deg.to_radians();
        let (sn, cs) = rad.sin_cos();
        Self {
            a: cs,
            b: sn,
            c: -sn,
            d: cs,
            e: 0.0,
            f: 0.0,
        }
    }

    /// Compose `self * rhs` (apply `rhs`, then `self`).
    pub fn concat(self, rhs: Self) -> Self {
        Self {
            a: self.a * rhs.a + self.c * rhs.b,
            b: self.b * rhs.a + self.d * rhs.b,
            c: self.a * rhs.c + self.c * rhs.d,
            d: self.b * rhs.c + self.d * rhs.d,
            e: self.a * rhs.e + self.c * rhs.f + self.e,
            f: self.b * rhs.e + self.d * rhs.f + self.f,
        }
    }

    #[inline]
    pub fn apply(self, [x, y]: [f64; 2]) -> [f64; 2] {
        [
            self.a * x + self.c * y + self.e,
            self.b * x + self.d * y + self.f,
        ]
    }

    /// Geometric mean scale factor `sqrt(|det|)` for scaling stroke widths proportionally.
    #[inline]
    pub fn uniform_scale(self) -> f64 {
        (self.a * self.d - self.b * self.c).abs().sqrt()
    }
}

/// Parse an SVG `transform="..."` attribute string into a composed [`Affine2D`].
pub fn parse_svg_transform(raw: &str) -> Affine2D {
    let mut acc = Affine2D::identity();
    let mut rest = raw.trim();
    while !rest.is_empty() {
        let Some(open) = rest.find('(') else {
            break;
        };
        let fn_name = rest[..open].trim().trim_start_matches(',').trim();
        let after_open = &rest[open + 1..];
        let Some(close) = after_open.find(')') else {
            break;
        };
        let nums = parse_number_list(&after_open[..close]);
        let step = match fn_name {
            "matrix" if nums.len() >= 6 => Some(Affine2D {
                a: nums[0],
                b: nums[1],
                c: nums[2],
                d: nums[3],
                e: nums[4],
                f: nums[5],
            }),
            "translate" if !nums.is_empty() => Some(Affine2D::translate(
                nums[0],
                nums.get(1).copied().unwrap_or(0.0),
            )),
            "scale" if !nums.is_empty() => Some(Affine2D::scale(
                nums[0],
                nums.get(1).copied().unwrap_or(nums[0]),
            )),
            "rotate" if !nums.is_empty() => {
                let ang = nums[0];
                if nums.len() >= 3 {
                    let cx = nums[1];
                    let cy = nums[2];
                    Some(
                        Affine2D::translate(cx, cy)
                            .concat(Affine2D::rotate_deg(ang))
                            .concat(Affine2D::translate(-cx, -cy)),
                    )
                } else {
                    Some(Affine2D::rotate_deg(ang))
                }
            }
            "skewX" if !nums.is_empty() => Some(Affine2D {
                a: 1.0,
                b: 0.0,
                c: nums[0].to_radians().tan(),
                d: 1.0,
                e: 0.0,
                f: 0.0,
            }),
            "skewY" if !nums.is_empty() => Some(Affine2D {
                a: 1.0,
                b: nums[0].to_radians().tan(),
                c: 0.0,
                d: 1.0,
                e: 0.0,
                f: 0.0,
            }),
            _ => None,
        };
        if let Some(m) = step {
            acc = acc.concat(m);
        }
        rest = after_open[close + 1..].trim();
    }
    acc
}

/// Parse whitespace- and comma-separated floating-point numbers (for `points`, `viewBox`, etc.).
pub fn parse_number_list(s: &str) -> Vec<f64> {
    let mut out = Vec::new();
    let mut cur = NumberScanner::new(s);
    while let Some(v) = cur.next_number() {
        out.push(v);
    }
    out
}

/// Parse a numeric SVG length value (stripping optional `px`/`pt` suffix).
pub fn parse_length(raw: &str) -> Option<f64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let stripped = s
        .strip_suffix("px")
        .or_else(|| s.strip_suffix("pt"))
        .unwrap_or(s)
        .trim();
    let v: f64 = stripped.parse().ok()?;
    v.is_finite().then_some(v)
}

struct NumberScanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> NumberScanner<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_sep(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if b.is_ascii_whitespace() || b == b',' {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_flag(&mut self) -> Option<bool> {
        self.skip_sep();
        match self.peek_byte()? {
            b'0' => {
                self.pos += 1;
                Some(false)
            }
            b'1' => {
                self.pos += 1;
                Some(true)
            }
            _ => None,
        }
    }

    fn next_number(&mut self) -> Option<f64> {
        self.skip_sep();
        let start = self.pos;
        if matches!(self.peek_byte(), Some(b'+' | b'-')) {
            self.pos += 1;
        }
        let mut saw_digit = false;
        while matches!(self.peek_byte(), Some(b'0'..=b'9')) {
            saw_digit = true;
            self.pos += 1;
        }
        if self.peek_byte() == Some(b'.') {
            self.pos += 1;
            while matches!(self.peek_byte(), Some(b'0'..=b'9')) {
                saw_digit = true;
                self.pos += 1;
            }
        }
        if !saw_digit {
            self.pos = start;
            return None;
        }
        if matches!(self.peek_byte(), Some(b'e' | b'E')) {
            let exp_pos = self.pos;
            self.pos += 1;
            if matches!(self.peek_byte(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let mut saw_exp = false;
            while matches!(self.peek_byte(), Some(b'0'..=b'9')) {
                saw_exp = true;
                self.pos += 1;
            }
            if !saw_exp {
                self.pos = exp_pos;
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
        let val: f64 = slice.parse().ok()?;
        val.is_finite().then_some(val)
    }

    fn has_number_next(&self) -> bool {
        let mut p = self.pos;
        while let Some(&b) = self.bytes.get(p) {
            if b.is_ascii_whitespace() || b == b',' {
                p += 1;
            } else {
                return matches!(b, b'0'..=b'9' | b'+' | b'-' | b'.');
            }
        }
        false
    }
}

/// Convert an SVG elliptical arc `(x1, y1) -> (x2, y2)` into cubic Bezier segments (W3C F.6.5/F.6.6).
#[allow(clippy::too_many_arguments)]
fn push_svg_arc_as_cubics(
    out: &mut Vec<PathSeg>,
    p1: [f64; 2],
    p2: [f64; 2],
    mut rx: f64,
    mut ry: f64,
    x_rot_deg: f64,
    large_arc: bool,
    sweep: bool,
) {
    if (p1[0] - p2[0]).abs() < 1e-12 && (p1[1] - p2[1]).abs() < 1e-12 {
        return;
    }
    rx = rx.abs();
    ry = ry.abs();
    if rx < 1e-9 || ry < 1e-9 {
        out.push(PathSeg::LineTo(p2));
        return;
    }
    let phi = x_rot_deg.to_radians();
    let (sin_phi, cos_phi) = phi.sin_cos();

    let dx2 = 0.5 * (p1[0] - p2[0]);
    let dy2 = 0.5 * (p1[1] - p2[1]);
    let x1p = cos_phi * dx2 + sin_phi * dy2;
    let y1p = -sin_phi * dx2 + cos_phi * dy2;

    let mut rx_sq = rx * rx;
    let mut ry_sq = ry * ry;
    let x1p_sq = x1p * x1p;
    let y1p_sq = y1p * y1p;

    let lambda = x1p_sq / rx_sq + y1p_sq / ry_sq;
    if lambda > 1.0 {
        let s = lambda.sqrt();
        rx *= s;
        ry *= s;
        rx_sq = rx * rx;
        ry_sq = ry * ry;
    }

    let num = (rx_sq * ry_sq - rx_sq * y1p_sq - ry_sq * x1p_sq).max(0.0);
    let den = (rx_sq * y1p_sq + ry_sq * x1p_sq).max(1e-18);
    let sign = if large_arc == sweep { -1.0 } else { 1.0 };
    let coef = sign * (num / den).sqrt();
    let cxp = coef * (rx * y1p / ry);
    let cyp = coef * (-ry * x1p / rx);

    let cx = cos_phi * cxp - sin_phi * cyp + 0.5 * (p1[0] + p2[0]);
    let cy = sin_phi * cxp + cos_phi * cyp + 0.5 * (p1[1] + p2[1]);

    let vec_angle = |ux: f64, uy: f64, vx: f64, vy: f64| -> f64 {
        let dot = ux * vx + uy * vy;
        let len = ((ux * ux + uy * uy) * (vx * vx + vy * vy))
            .sqrt()
            .max(1e-18);
        let cos_a = (dot / len).clamp(-1.0, 1.0);
        let ang = cos_a.acos();
        if ux * vy - uy * vx < 0.0 { -ang } else { ang }
    };

    let ux = (x1p - cxp) / rx;
    let uy = (y1p - cyp) / ry;
    let vx = (-x1p - cxp) / rx;
    let vy = (-y1p - cyp) / ry;

    let theta1 = vec_angle(1.0, 0.0, ux, uy);
    let mut dtheta = vec_angle(ux, uy, vx, vy);
    if !sweep && dtheta > 0.0 {
        dtheta -= 2.0 * PI;
    } else if sweep && dtheta < 0.0 {
        dtheta += 2.0 * PI;
    }

    let n_segs = ((dtheta.abs() / (0.5 * PI)).ceil() as usize).clamp(1, 16);
    let delta = dtheta / (n_segs as f64);
    let alpha = (4.0 / 3.0) * (0.25 * delta).tan();

    let map_unit = |tx: f64, ty: f64| -> [f64; 2] {
        let ex = rx * tx;
        let ey = ry * ty;
        [
            cos_phi * ex - sin_phi * ey + cx,
            sin_phi * ex + cos_phi * ey + cy,
        ]
    };

    for i in 0..n_segs {
        let t0 = theta1 + (i as f64) * delta;
        let t1 = t0 + delta;
        let (s0, c0) = t0.sin_cos();
        let (s1, c1) = t1.sin_cos();
        let q1 = map_unit(c0 - alpha * s0, s0 + alpha * c0);
        let q2 = map_unit(c1 + alpha * s1, s1 - alpha * c1);
        let end = if i + 1 == n_segs {
            p2
        } else {
            map_unit(c1, s1)
        };
        out.push(PathSeg::CubicTo(q1, q2, end));
    }
}

/// Parse an SVG `<path d="...">` attribute into absolute [`PathSeg`] commands.
pub fn parse_svg_path_d(d: &str) -> Vec<PathSeg> {
    let mut out = Vec::new();
    let mut sc = NumberScanner::new(d);
    let mut cmd: Option<u8> = None;
    let mut cur = [0.0, 0.0];
    let mut start = [0.0, 0.0];
    let mut last_cubic_ctrl: Option<[f64; 2]> = None;
    let mut last_quad_ctrl: Option<[f64; 2]> = None;

    loop {
        sc.skip_sep();
        let Some(b) = sc.peek_byte() else {
            break;
        };
        if b.is_ascii_alphabetic() {
            cmd = Some(b);
            sc.pos += 1;
        } else if cmd.is_none() {
            break;
        }
        let Some(active) = cmd else {
            break;
        };
        let rel = active.is_ascii_lowercase();
        match active.to_ascii_uppercase() {
            b'M' => {
                let (Some(x), Some(y)) = (sc.next_number(), sc.next_number()) else {
                    break;
                };
                cur = if rel {
                    [cur[0] + x, cur[1] + y]
                } else {
                    [x, y]
                };
                start = cur;
                out.push(PathSeg::MoveTo(cur));
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                // Subsequent coordinate pairs after M/m are implicit L/l.
                cmd = Some(if rel { b'l' } else { b'L' });
            }
            b'L' => {
                let (Some(x), Some(y)) = (sc.next_number(), sc.next_number()) else {
                    break;
                };
                cur = if rel {
                    [cur[0] + x, cur[1] + y]
                } else {
                    [x, y]
                };
                out.push(PathSeg::LineTo(cur));
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            b'H' => {
                let Some(x) = sc.next_number() else {
                    break;
                };
                cur[0] = if rel { cur[0] + x } else { x };
                out.push(PathSeg::LineTo(cur));
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            b'V' => {
                let Some(y) = sc.next_number() else {
                    break;
                };
                cur[1] = if rel { cur[1] + y } else { y };
                out.push(PathSeg::LineTo(cur));
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            b'C' => {
                let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x), Some(y)) = (
                    sc.next_number(),
                    sc.next_number(),
                    sc.next_number(),
                    sc.next_number(),
                    sc.next_number(),
                    sc.next_number(),
                ) else {
                    break;
                };
                let c1 = if rel {
                    [cur[0] + x1, cur[1] + y1]
                } else {
                    [x1, y1]
                };
                let c2 = if rel {
                    [cur[0] + x2, cur[1] + y2]
                } else {
                    [x2, y2]
                };
                let end = if rel {
                    [cur[0] + x, cur[1] + y]
                } else {
                    [x, y]
                };
                out.push(PathSeg::CubicTo(c1, c2, end));
                last_cubic_ctrl = Some(c2);
                last_quad_ctrl = None;
                cur = end;
            }
            b'S' => {
                let (Some(x2), Some(y2), Some(x), Some(y)) = (
                    sc.next_number(),
                    sc.next_number(),
                    sc.next_number(),
                    sc.next_number(),
                ) else {
                    break;
                };
                let c1 = match last_cubic_ctrl {
                    Some(prev) => [2.0 * cur[0] - prev[0], 2.0 * cur[1] - prev[1]],
                    None => cur,
                };
                let c2 = if rel {
                    [cur[0] + x2, cur[1] + y2]
                } else {
                    [x2, y2]
                };
                let end = if rel {
                    [cur[0] + x, cur[1] + y]
                } else {
                    [x, y]
                };
                out.push(PathSeg::CubicTo(c1, c2, end));
                last_cubic_ctrl = Some(c2);
                last_quad_ctrl = None;
                cur = end;
            }
            b'Q' => {
                let (Some(x1), Some(y1), Some(x), Some(y)) = (
                    sc.next_number(),
                    sc.next_number(),
                    sc.next_number(),
                    sc.next_number(),
                ) else {
                    break;
                };
                let c = if rel {
                    [cur[0] + x1, cur[1] + y1]
                } else {
                    [x1, y1]
                };
                let end = if rel {
                    [cur[0] + x, cur[1] + y]
                } else {
                    [x, y]
                };
                out.push(PathSeg::QuadTo(c, end));
                last_quad_ctrl = Some(c);
                last_cubic_ctrl = None;
                cur = end;
            }
            b'T' => {
                let (Some(x), Some(y)) = (sc.next_number(), sc.next_number()) else {
                    break;
                };
                let c = match last_quad_ctrl {
                    Some(prev) => [2.0 * cur[0] - prev[0], 2.0 * cur[1] - prev[1]],
                    None => cur,
                };
                let end = if rel {
                    [cur[0] + x, cur[1] + y]
                } else {
                    [x, y]
                };
                out.push(PathSeg::QuadTo(c, end));
                last_quad_ctrl = Some(c);
                last_cubic_ctrl = None;
                cur = end;
            }
            b'A' => {
                let (
                    Some(rx),
                    Some(ry),
                    Some(x_rot),
                    Some(large_arc),
                    Some(sweep),
                    Some(x),
                    Some(y),
                ) = (
                    sc.next_number(),
                    sc.next_number(),
                    sc.next_number(),
                    sc.next_flag(),
                    sc.next_flag(),
                    sc.next_number(),
                    sc.next_number(),
                )
                else {
                    break;
                };
                let end = if rel {
                    [cur[0] + x, cur[1] + y]
                } else {
                    [x, y]
                };
                push_svg_arc_as_cubics(&mut out, cur, end, rx, ry, x_rot, large_arc, sweep);
                cur = end;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            b'Z' => {
                out.push(PathSeg::Close);
                cur = start;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                if !sc.has_number_next() {
                    cmd = None;
                }
            }
            _ => break,
        }
    }
    out
}

/// Build an exact 4-cubic-Bezier ellipse path centered at `(cx, cy)` with radii `(rx, ry)`.
pub fn ellipse_path(cx: f64, cy: f64, rx: f64, ry: f64) -> Vec<PathSeg> {
    if rx <= 0.0 || ry <= 0.0 || !rx.is_finite() || !ry.is_finite() {
        return Vec::new();
    }
    let kx = rx * KAPPA;
    let ky = ry * KAPPA;
    vec![
        PathSeg::MoveTo([cx + rx, cy]),
        PathSeg::CubicTo([cx + rx, cy + ky], [cx + kx, cy + ry], [cx, cy + ry]),
        PathSeg::CubicTo([cx - kx, cy + ry], [cx - rx, cy + ky], [cx - rx, cy]),
        PathSeg::CubicTo([cx - rx, cy - ky], [cx - kx, cy - ry], [cx, cy - ry]),
        PathSeg::CubicTo([cx + kx, cy - ry], [cx + rx, cy - ky], [cx + rx, cy]),
        PathSeg::Close,
    ]
}

/// Build a rectangle or rounded-rectangle path.
pub fn rect_path(x: f64, y: f64, w: f64, h: f64, rx: f64, ry: f64) -> Vec<PathSeg> {
    if w <= 0.0 || h <= 0.0 || !w.is_finite() || !h.is_finite() {
        return Vec::new();
    }
    let rx = rx.max(0.0).min(0.5 * w);
    let ry = ry.max(0.0).min(0.5 * h);
    if rx < 1e-6 || ry < 1e-6 {
        return vec![
            PathSeg::MoveTo([x, y]),
            PathSeg::LineTo([x + w, y]),
            PathSeg::LineTo([x + w, y + h]),
            PathSeg::LineTo([x, y + h]),
            PathSeg::Close,
        ];
    }
    let kx = rx * KAPPA;
    let ky = ry * KAPPA;
    vec![
        PathSeg::MoveTo([x + rx, y]),
        PathSeg::LineTo([x + w - rx, y]),
        PathSeg::CubicTo([x + w - rx + kx, y], [x + w, y + ry - ky], [x + w, y + ry]),
        PathSeg::LineTo([x + w, y + h - ry]),
        PathSeg::CubicTo(
            [x + w, y + h - ry + ky],
            [x + w - rx + kx, y + h],
            [x + w - rx, y + h],
        ),
        PathSeg::LineTo([x + rx, y + h]),
        PathSeg::CubicTo([x + rx - kx, y + h], [x, y + h - ry + ky], [x, y + h - ry]),
        PathSeg::LineTo([x, y + ry]),
        PathSeg::CubicTo([x, y + ry - ky], [x + rx - kx, y], [x + rx, y]),
        PathSeg::Close,
    ]
}

/// Apply an [`Affine2D`] transform to every coordinate in a [`PathSeg`] slice.
pub fn transform_segments(segments: &[PathSeg], xf: Affine2D) -> Vec<PathSeg> {
    segments
        .iter()
        .map(|&seg| match seg {
            PathSeg::MoveTo(p) => PathSeg::MoveTo(xf.apply(p)),
            PathSeg::LineTo(p) => PathSeg::LineTo(xf.apply(p)),
            PathSeg::QuadTo(c, p) => PathSeg::QuadTo(xf.apply(c), xf.apply(p)),
            PathSeg::CubicTo(c1, c2, p) => {
                PathSeg::CubicTo(xf.apply(c1), xf.apply(c2), xf.apply(p))
            }
            PathSeg::Close => PathSeg::Close,
        })
        .collect()
}
