//! 2D marker tessellation on [`MeshBuilder2D`].

use std::f64::consts::{FRAC_PI_2, FRAC_PI_6, PI};

use plotato_style::{Color, MarkerShape};

use super::MeshBuilder2D;
use crate::tessellate::color_to_arr;

impl MeshBuilder2D {
    pub(crate) fn push_marker(
        &mut self,
        shape: MarkerShape,
        pos: (f64, f64),
        size_pt: f64,
        fill: Color,
        edge: (Option<Color>, f64),
        alpha: f32,
    ) {
        let (cx, cy) = pos;
        let (edgecolor, edgewidth) = edge;
        if shape == MarkerShape::None
            || !cx.is_finite()
            || !cy.is_finite()
            || !size_pt.is_finite()
            || size_pt <= 0.0
        {
            return;
        }
        let edgewidth = if edgewidth.is_finite() && edgewidth > 0.0 {
            edgewidth
        } else {
            0.0
        };
        let r = 0.5 * size_pt;
        let fill_col = color_to_arr(fill, alpha);
        let has_fill = fill_col[3] > 0.0;
        let explicit_edge_col = edgecolor
            .map(|ec| color_to_arr(ec, alpha))
            .filter(|arr| arr[3] > 0.0);
        let stroke_col = explicit_edge_col.filter(|_| edgewidth > 0.0);
        if !has_fill && explicit_edge_col.is_none() {
            return;
        }

        match shape {
            MarkerShape::None => {}
            MarkerShape::Circle => {
                let segs = if r >= 3.0 { 18 } else { 12 };
                if has_fill {
                    let center = self.push_vert(cx, cy, fill_col);
                    let first = self.verts.len() as u32;
                    for s in 0..segs {
                        let ang = (s as f64 / segs as f64) * 2.0 * PI;
                        self.push_vert(cx + r * ang.cos(), cy + r * ang.sin(), fill_col);
                    }
                    for s in 0..segs {
                        let next = (s + 1) % segs;
                        self.push_tri(center, first + s as u32, first + next as u32);
                    }
                }
                if let Some(sc) = stroke_col {
                    self.push_ring(cx, cy, r, edgewidth, segs, sc);
                }
            }
            MarkerShape::Square => {
                let side = 1.75 * r;
                let half = 0.5 * side;
                if has_fill {
                    self.push_rect(cx - half, cy - half, side, side, fill_col);
                }
                if let Some(sc) = stroke_col {
                    self.push_rect_outline(cx - half, cy - half, side, side, edgewidth, sc);
                }
            }
            MarkerShape::TriangleUp => {
                let rt = r * 1.15;
                let dx = rt * 0.866_025_4;
                let dy_bot = rt * 0.55;
                let pts = [
                    (cx, cy - rt),
                    (cx + dx, cy + dy_bot),
                    (cx - dx, cy + dy_bot),
                ];
                if has_fill {
                    self.push_convex_poly(&pts, fill_col);
                }
                if let Some(sc) = stroke_col {
                    let closed = [pts[0], pts[1], pts[2], pts[0]];
                    self.push_solid_polyline(&closed, edgewidth, sc);
                }
            }
            MarkerShape::TriangleDown => {
                let rt = r * 1.15;
                let dx = rt * 0.866_025_4;
                let dy_top = rt * 0.55;
                let pts = [
                    (cx, cy + rt),
                    (cx + dx, cy - dy_top),
                    (cx - dx, cy - dy_top),
                ];
                if has_fill {
                    self.push_convex_poly(&pts, fill_col);
                }
                if let Some(sc) = stroke_col {
                    let closed = [pts[0], pts[1], pts[2], pts[0]];
                    self.push_solid_polyline(&closed, edgewidth, sc);
                }
            }
            MarkerShape::Diamond => {
                let rd = r * 1.12;
                let pts = [(cx, cy - rd), (cx + rd, cy), (cx, cy + rd), (cx - rd, cy)];
                if has_fill {
                    self.push_convex_poly(&pts, fill_col);
                }
                if let Some(sc) = stroke_col {
                    let closed = [pts[0], pts[1], pts[2], pts[3], pts[0]];
                    self.push_solid_polyline(&closed, edgewidth, sc);
                }
            }
            MarkerShape::Plus => {
                let sw = (r * 0.45).max(edgewidth).max(0.8);
                let col = explicit_edge_col.unwrap_or(fill_col);
                self.push_line_segment(cx - r, cy, cx + r, cy, sw, col);
                self.push_line_segment(cx, cy - r, cx, cy + r, sw, col);
            }
            MarkerShape::Cross => {
                let d = r * 0.78;
                let sw = (r * 0.45).max(edgewidth).max(0.8);
                let col = explicit_edge_col.unwrap_or(fill_col);
                self.push_line_segment(cx - d, cy - d, cx + d, cy + d, sw, col);
                self.push_line_segment(cx - d, cy + d, cx + d, cy - d, sw, col);
            }
            MarkerShape::Star => {
                let r_outer = r * 1.2;
                let r_inner = r * 0.48;
                let mut ring = [(0.0, 0.0); 11];
                for (i, slot) in ring.iter_mut().take(10).enumerate() {
                    let rad = if i % 2 == 0 { r_outer } else { r_inner };
                    let ang = -FRAC_PI_2 + (i as f64) * (PI / 5.0);
                    let (sin_a, cos_a) = ang.sin_cos();
                    *slot = (cx + rad * cos_a, cy + rad * sin_a);
                }
                if has_fill {
                    let center = self.push_vert(cx, cy, fill_col);
                    let first = self.verts.len() as u32;
                    for &(px, py) in &ring[..10] {
                        self.push_vert(px, py, fill_col);
                    }
                    for i in 0..10 {
                        let next = (i + 1) % 10;
                        self.push_tri(center, first + i as u32, first + next as u32);
                    }
                }
                if let Some(sc) = stroke_col {
                    ring[10] = ring[0];
                    self.push_solid_polyline(&ring, edgewidth, sc);
                }
            }
            MarkerShape::Hexagon => {
                let rh = r * 1.08;
                let mut pts = [(0.0, 0.0); 7];
                for (i, slot) in pts.iter_mut().take(6).enumerate() {
                    let ang = -FRAC_PI_6 + (i as f64) * (PI / 3.0);
                    let (sin_a, cos_a) = ang.sin_cos();
                    *slot = (cx + rh * cos_a, cy + rh * sin_a);
                }
                if has_fill {
                    self.push_convex_poly(&pts[..6], fill_col);
                }
                if let Some(sc) = stroke_col {
                    pts[6] = pts[0];
                    self.push_solid_polyline(&pts, edgewidth, sc);
                }
            }
            MarkerShape::HalfCircleLeft => {
                let segs = if r >= 3.0 { 18 } else { 12 };
                if has_fill {
                    let half_segs = (segs / 2).max(6);
                    let center = self.push_vert(cx, cy, fill_col);
                    let first = self.verts.len() as u32;
                    for s in 0..=half_segs {
                        let ang = FRAC_PI_2 + (s as f64 / half_segs as f64) * PI;
                        self.push_vert(cx + r * ang.cos(), cy + r * ang.sin(), fill_col);
                    }
                    for s in 0..half_segs {
                        self.push_tri(center, first + s as u32, first + (s + 1) as u32);
                    }
                }
                if let Some(sc) = stroke_col {
                    self.push_ring(cx, cy, r, edgewidth, segs, sc);
                }
            }
            MarkerShape::HLine => {
                let sw = (r * 0.45).max(edgewidth).max(0.8);
                let col = explicit_edge_col.unwrap_or(fill_col);
                self.push_line_segment(cx - r, cy, cx + r, cy, sw, col);
            }
            MarkerShape::VLine => {
                let sw = (r * 0.45).max(edgewidth).max(0.8);
                let col = explicit_edge_col.unwrap_or(fill_col);
                self.push_line_segment(cx, cy - r, cx, cy + r, sw, col);
            }
            MarkerShape::XFilled => {
                let h = r * 0.5;
                let a = r;
                let ring = [
                    (cx - h, cy - a),
                    (cx, cy - h),
                    (cx + h, cy - a),
                    (cx + a, cy - h),
                    (cx + h, cy),
                    (cx + a, cy + h),
                    (cx + h, cy + a),
                    (cx, cy + h),
                    (cx - h, cy + a),
                    (cx - a, cy + h),
                    (cx - h, cy),
                    (cx - a, cy - h),
                ];
                if has_fill {
                    let center = self.push_vert(cx, cy, fill_col);
                    let first = self.verts.len() as u32;
                    for &(px, py) in &ring {
                        self.push_vert(px, py, fill_col);
                    }
                    for i in 0..ring.len() {
                        let next = (i + 1) % ring.len();
                        self.push_tri(center, first + i as u32, first + next as u32);
                    }
                }
                if let Some(sc) = stroke_col {
                    let mut closed = [(0.0, 0.0); 13];
                    closed[..12].copy_from_slice(&ring);
                    closed[12] = ring[0];
                    self.push_solid_polyline(&closed, edgewidth, sc);
                }
            }
            MarkerShape::PlusFilled => {
                let t = r / 3.0;
                let a = r;
                let ring = [
                    (cx - t, cy - a),
                    (cx + t, cy - a),
                    (cx + t, cy - t),
                    (cx + a, cy - t),
                    (cx + a, cy + t),
                    (cx + t, cy + t),
                    (cx + t, cy + a),
                    (cx - t, cy + a),
                    (cx - t, cy + t),
                    (cx - a, cy + t),
                    (cx - a, cy - t),
                    (cx - t, cy - t),
                ];
                if has_fill {
                    let center = self.push_vert(cx, cy, fill_col);
                    let first = self.verts.len() as u32;
                    for &(px, py) in &ring {
                        self.push_vert(px, py, fill_col);
                    }
                    for i in 0..ring.len() {
                        let next = (i + 1) % ring.len();
                        self.push_tri(center, first + i as u32, first + next as u32);
                    }
                }
                if let Some(sc) = stroke_col {
                    let mut closed = [(0.0, 0.0); 13];
                    closed[..12].copy_from_slice(&ring);
                    closed[12] = ring[0];
                    self.push_solid_polyline(&closed, edgewidth, sc);
                }
            }
            MarkerShape::TriangleRight => {
                let rt = r * 1.15;
                let dy = rt * 0.866_025_4;
                let dx_left = rt * 0.55;
                let pts = [
                    (cx + rt, cy),
                    (cx - dx_left, cy + dy),
                    (cx - dx_left, cy - dy),
                ];
                if has_fill {
                    self.push_convex_poly(&pts, fill_col);
                }
                if let Some(sc) = stroke_col {
                    let closed = [pts[0], pts[1], pts[2], pts[0]];
                    self.push_solid_polyline(&closed, edgewidth, sc);
                }
            }
            MarkerShape::TriangleLeft => {
                let rt = r * 1.15;
                let dy = rt * 0.866_025_4;
                let dx_right = rt * 0.55;
                let pts = [
                    (cx - rt, cy),
                    (cx + dx_right, cy - dy),
                    (cx + dx_right, cy + dy),
                ];
                if has_fill {
                    self.push_convex_poly(&pts, fill_col);
                }
                if let Some(sc) = stroke_col {
                    let closed = [pts[0], pts[1], pts[2], pts[0]];
                    self.push_solid_polyline(&closed, edgewidth, sc);
                }
            }
            MarkerShape::Pentagon => {
                let rp = r * 1.1;
                let mut pts = [(0.0, 0.0); 6];
                for (i, slot) in pts.iter_mut().take(5).enumerate() {
                    let ang = -FRAC_PI_2 + (i as f64) * (2.0 * PI / 5.0);
                    let (sin_a, cos_a) = ang.sin_cos();
                    *slot = (cx + rp * cos_a, cy + rp * sin_a);
                }
                if has_fill {
                    self.push_convex_poly(&pts[..5], fill_col);
                }
                if let Some(sc) = stroke_col {
                    pts[5] = pts[0];
                    self.push_solid_polyline(&pts, edgewidth, sc);
                }
            }
            MarkerShape::Octagon => {
                let ro = r * 1.05;
                let mut pts = [(0.0, 0.0); 9];
                for (i, slot) in pts.iter_mut().take(8).enumerate() {
                    let ang =
                        std::f64::consts::FRAC_PI_8 + (i as f64) * std::f64::consts::FRAC_PI_4;
                    let (sin_a, cos_a) = ang.sin_cos();
                    *slot = (cx + ro * cos_a, cy + ro * sin_a);
                }
                if has_fill {
                    self.push_convex_poly(&pts[..8], fill_col);
                }
                if let Some(sc) = stroke_col {
                    pts[8] = pts[0];
                    self.push_solid_polyline(&pts, edgewidth, sc);
                }
            }
            MarkerShape::Point => {
                let rp = r * 0.45;
                let segs = 12usize;
                if has_fill {
                    let center = self.push_vert(cx, cy, fill_col);
                    let first = self.verts.len() as u32;
                    for s in 0..segs {
                        let ang = (s as f64 / segs as f64) * 2.0 * PI;
                        self.push_vert(cx + rp * ang.cos(), cy + rp * ang.sin(), fill_col);
                    }
                    for s in 0..segs {
                        let next = (s + 1) % segs;
                        self.push_tri(center, first + s as u32, first + next as u32);
                    }
                }
                if let Some(sc) = stroke_col {
                    self.push_ring(cx, cy, rp, edgewidth, segs, sc);
                }
            }
            MarkerShape::Pixel => {
                let half = r * 0.35;
                let side = 2.0 * half;
                if has_fill {
                    self.push_rect(cx - half, cy - half, side, side, fill_col);
                }
                if let Some(sc) = stroke_col {
                    self.push_rect_outline(cx - half, cy - half, side, side, edgewidth, sc);
                }
            }
            MarkerShape::TriDown
            | MarkerShape::TriUp
            | MarkerShape::TriLeft
            | MarkerShape::TriRight => {
                let sw = (r * 0.45).max(edgewidth).max(0.8);
                let col = explicit_edge_col.unwrap_or(fill_col);
                let s = r * 0.866_025_4;
                let h = r * 0.5;
                let prongs = match shape {
                    MarkerShape::TriDown => [(cx, cy + r), (cx + s, cy - h), (cx - s, cy - h)],
                    MarkerShape::TriUp => [(cx, cy - r), (cx + s, cy + h), (cx - s, cy + h)],
                    MarkerShape::TriLeft => [(cx - r, cy), (cx + h, cy - s), (cx + h, cy + s)],
                    MarkerShape::TriRight => [(cx + r, cy), (cx - h, cy - s), (cx - h, cy + s)],
                    _ => unreachable!(),
                };
                for &(px, py) in &prongs {
                    self.push_line_segment(cx, cy, px, py, sw, col);
                }
            }
        }
    }

    fn push_ring(&mut self, cx: f64, cy: f64, r: f64, width: f64, segs: usize, col: [f32; 4]) {
        let hw = 0.5 * width;
        let r_in = (r - hw).max(0.0);
        let r_out = r + hw;
        let base = self.verts.len() as u32;
        for s in 0..segs {
            let ang = (s as f64 / segs as f64) * 2.0 * PI;
            let (sin_a, cos_a) = ang.sin_cos();
            self.push_vert(cx + r_in * cos_a, cy + r_in * sin_a, col);
            self.push_vert(cx + r_out * cos_a, cy + r_out * sin_a, col);
        }
        for s in 0..segs {
            let n = (s + 1) % segs;
            let i0 = base + (s * 2) as u32;
            let o0 = i0 + 1;
            let i1 = base + (n * 2) as u32;
            let o1 = i1 + 1;
            self.push_tri(i0, o0, o1);
            self.push_tri(i0, o1, i1);
        }
    }
}
