//! 2D/3D mesh builders, icosphere templates, data mappers, and clipping primitives.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_6, PI};

use glam::Vec3;
use plotato_core::{Camera3D, ScaleKind, scale_normalize};
use plotato_layout::Rect;
use plotato_style::{Color, LineStyle, MarkerShape};

use crate::context::{Vertex2D, Vertex3D};

use super::color_to_arr;

pub(crate) struct MeshBuilder2D {
    pub verts: Vec<Vertex2D>,
    pub indices: Vec<u32>,
    clip_box: (f64, f64, f64, f64),
}

impl MeshBuilder2D {
    pub(crate) fn new(fig_width_pt: f64, fig_height_pt: f64) -> Self {
        let pad = 64.0;
        let w = if fig_width_pt.is_finite() && fig_width_pt > 0.0 {
            fig_width_pt
        } else {
            1000.0
        };
        let h = if fig_height_pt.is_finite() && fig_height_pt > 0.0 {
            fig_height_pt
        } else {
            1000.0
        };
        Self {
            verts: Vec::with_capacity(4096),
            indices: Vec::with_capacity(8192),
            clip_box: (-pad, -pad, w + pad, h + pad),
        }
    }

    #[inline]
    pub(crate) fn idx_pos(&self) -> u32 {
        self.indices.len() as u32
    }

    #[inline]
    pub(crate) fn push_vert(&mut self, x: f64, y: f64, col: [f32; 4]) -> u32 {
        let idx = self.verts.len() as u32;
        self.verts.push(Vertex2D {
            pos: [x as f32, y as f32],
            color: col,
        });
        idx
    }

    #[inline]
    pub(crate) fn push_tri(&mut self, a: u32, b: u32, c: u32) {
        self.indices.push(a);
        self.indices.push(b);
        self.indices.push(c);
    }

    pub(crate) fn push_quad(
        &mut self,
        p0: (f64, f64),
        p1: (f64, f64),
        p2: (f64, f64),
        p3: (f64, f64),
        col: [f32; 4],
    ) {
        if col[3] <= 0.0
            || !p0.0.is_finite()
            || !p0.1.is_finite()
            || !p1.0.is_finite()
            || !p1.1.is_finite()
            || !p2.0.is_finite()
            || !p2.1.is_finite()
            || !p3.0.is_finite()
            || !p3.1.is_finite()
        {
            return;
        }
        let i0 = self.push_vert(p0.0, p0.1, col);
        let i1 = self.push_vert(p1.0, p1.1, col);
        let i2 = self.push_vert(p2.0, p2.1, col);
        let i3 = self.push_vert(p3.0, p3.1, col);
        self.push_tri(i0, i1, i2);
        self.push_tri(i0, i2, i3);
    }

    pub(crate) fn push_rect(&mut self, x: f64, y: f64, w: f64, h: f64, col: [f32; 4]) {
        if !x.is_finite()
            || !y.is_finite()
            || !w.is_finite()
            || !h.is_finite()
            || w <= 0.0
            || h <= 0.0
            || col[3] <= 0.0
        {
            return;
        }
        self.push_quad((x, y), (x + w, y), (x + w, y + h), (x, y + h), col);
    }

    pub(crate) fn push_rect_outline(
        &mut self,
        x: f64,
        y: f64,
        w: f64,
        h: f64,
        lw: f64,
        col: [f32; 4],
    ) {
        if !x.is_finite()
            || !y.is_finite()
            || !w.is_finite()
            || !h.is_finite()
            || !lw.is_finite()
            || w <= 0.0
            || h <= 0.0
            || lw <= 0.0
            || col[3] <= 0.0
        {
            return;
        }
        let hw = 0.5 * lw;
        // Top & bottom bars span full outer width so corners are crisp without overlap.
        self.push_rect(x - hw, y - hw, w + lw, lw, col);
        self.push_rect(x - hw, y + h - hw, w + lw, lw, col);
        // Left & right bars fill the inner vertical span between top and bottom bars.
        let inner_h = (h - lw).max(0.0);
        if inner_h > 0.0 {
            self.push_rect(x - hw, y + hw, lw, inner_h, col);
            self.push_rect(x + w - hw, y + hw, lw, inner_h, col);
        }
    }

    pub(crate) fn push_convex_poly(&mut self, pts: &[(f64, f64)], col: [f32; 4]) {
        if pts.len() < 3
            || col[3] <= 0.0
            || pts.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite())
        {
            return;
        }
        let base = self.verts.len() as u32;
        for &(px, py) in pts {
            self.verts.push(Vertex2D {
                pos: [px as f32, py as f32],
                color: col,
            });
        }
        for i in 1..(pts.len() as u32 - 1) {
            self.push_tri(base, base + i, base + i + 1);
        }
    }

    pub(crate) fn push_line_segment(
        &mut self,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        width: f64,
        col: [f32; 4],
    ) {
        if !width.is_finite()
            || width <= 0.0
            || col[3] <= 0.0
            || !x0.is_finite()
            || !y0.is_finite()
            || !x1.is_finite()
            || !y1.is_finite()
        {
            return;
        }
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len = dx.hypot(dy);
        if !len.is_finite() || len < 1e-6 {
            return;
        }
        let hw = 0.5 * width;
        let nx = (-dy / len) * hw;
        let ny = (dx / len) * hw;
        self.push_quad(
            (x0 + nx, y0 + ny),
            (x1 + nx, y1 + ny),
            (x1 - nx, y1 - ny),
            (x0 - nx, y0 - ny),
            col,
        );
    }

    /// Tessellate a continuous polyline with optional custom dash pattern, offset, and cap style.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_polyline_styled(
        &mut self,
        pts: &[(f64, f64)],
        width: f64,
        linestyle: LineStyle,
        dash_pattern: Option<&[f64]>,
        dash_offset: Option<f64>,
        capstyle: Option<plotato_style::LineCap>,
        col: [f32; 4],
    ) {
        let custom_dashes = dash_pattern.and_then(plotato_style::normalize_dash_pattern);
        if pts.len() < 2
            || !width.is_finite()
            || width <= 0.0
            || col[3] <= 0.0
            || (linestyle == LineStyle::None && custom_dashes.is_none())
        {
            return;
        }
        let dashes = custom_dashes.unwrap_or_else(|| linestyle.dash_array(width));
        let off = dash_offset.filter(|v| v.is_finite()).unwrap_or(0.0);
        if dashes.is_empty() {
            let eff_cap = Some(capstyle.unwrap_or(plotato_style::LineCap::Round));
            self.push_solid_polyline_capped(pts, width, eff_cap, col);
        } else {
            let eff_cap = Some(capstyle.unwrap_or(plotato_style::LineCap::Butt));
            self.push_dashed_polyline_styled(pts, width, &dashes, off, eff_cap, col);
        }
    }

    fn push_solid_polyline_capped(
        &mut self,
        pts: &[(f64, f64)],
        width: f64,
        capstyle: Option<plotato_style::LineCap>,
        col: [f32; 4],
    ) {
        let cap = capstyle.unwrap_or(plotato_style::LineCap::Butt);
        if matches!(cap, plotato_style::LineCap::Butt) {
            self.push_solid_polyline(pts, width, col);
            return;
        }
        let mut clean: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
        for &p in pts {
            if !p.0.is_finite() || !p.1.is_finite() {
                continue;
            }
            if let Some(&prev) = clean.last()
                && (p.0 - prev.0).hypot(p.1 - prev.1) < 1e-5
            {
                continue;
            }
            clean.push(p);
        }
        if clean.len() < 2 {
            return;
        }
        let hw = 0.5 * width;
        match cap {
            plotato_style::LineCap::Square => {
                let d0x = clean[1].0 - clean[0].0;
                let d0y = clean[1].1 - clean[0].1;
                let l0 = d0x.hypot(d0y).max(1e-9);
                clean[0].0 -= (d0x / l0) * hw;
                clean[0].1 -= (d0y / l0) * hw;
                let last = clean.len() - 1;
                let d1x = clean[last].0 - clean[last - 1].0;
                let d1y = clean[last].1 - clean[last - 1].1;
                let l1 = d1x.hypot(d1y).max(1e-9);
                clean[last].0 += (d1x / l1) * hw;
                clean[last].1 += (d1y / l1) * hw;
                self.push_solid_polyline(&clean, width, col);
            }
            plotato_style::LineCap::Round => {
                self.push_solid_polyline(&clean, width, col);
                let mut emit_semicircle_cap = |cx: f64, cy: f64, ux: f64, uy: f64| {
                    // Outward semicircle spanning -PI/2..=+PI/2 around unit direction (ux, uy),
                    // avoiding any overdraw with the polyline body for semi-transparent strokes.
                    const SEGS: usize = 12;
                    let nx = -uy;
                    let ny = ux;
                    let center = self.push_vert(cx, cy, col);
                    let mut prev = self.push_vert(cx - nx * hw, cy - ny * hw, col);
                    for k in 1..=SEGS {
                        let theta = -std::f64::consts::FRAC_PI_2
                            + std::f64::consts::PI * (k as f64 / SEGS as f64);
                        let c = theta.cos();
                        let s = theta.sin();
                        let px = cx + hw * (c * ux + s * nx);
                        let py = cy + hw * (c * uy + s * ny);
                        let cur = self.push_vert(px, py, col);
                        self.push_tri(center, prev, cur);
                        prev = cur;
                    }
                };
                let d0x = clean[0].0 - clean[1].0;
                let d0y = clean[0].1 - clean[1].1;
                let l0 = d0x.hypot(d0y).max(1e-9);
                emit_semicircle_cap(clean[0].0, clean[0].1, d0x / l0, d0y / l0);
                let last = clean.len() - 1;
                let d1x = clean[last].0 - clean[last - 1].0;
                let d1y = clean[last].1 - clean[last - 1].1;
                let l1 = d1x.hypot(d1y).max(1e-9);
                emit_semicircle_cap(clean[last].0, clean[last].1, d1x / l1, d1y / l1);
            }
            plotato_style::LineCap::Butt => {
                self.push_solid_polyline(&clean, width, col);
            }
        }
    }

    /// Tessellate a continuous polyline with miter/bevel joins (zero self-overlap) and optional dashes.
    pub(crate) fn push_polyline(
        &mut self,
        pts: &[(f64, f64)],
        width: f64,
        linestyle: LineStyle,
        col: [f32; 4],
    ) {
        if pts.len() < 2
            || !width.is_finite()
            || width <= 0.0
            || col[3] <= 0.0
            || linestyle == LineStyle::None
        {
            return;
        }
        let dashes = linestyle.dash_array(width);
        if dashes.is_empty() {
            self.push_solid_polyline(pts, width, col);
        } else {
            self.push_dashed_polyline(pts, width, &dashes, col);
        }
    }

    pub(crate) fn push_solid_polyline(&mut self, pts: &[(f64, f64)], width: f64, col: [f32; 4]) {
        // Filter consecutive duplicate points to avoid zero-length segments.
        let mut clean: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
        for &p in pts {
            if !p.0.is_finite() || !p.1.is_finite() {
                continue;
            }
            if let Some(&prev) = clean.last()
                && (p.0 - prev.0).hypot(p.1 - prev.1) < 1e-5
            {
                continue;
            }
            clean.push(p);
        }
        if clean.len() < 2 {
            return;
        }
        if clean.len() == 2 {
            self.push_line_segment(clean[0].0, clean[0].1, clean[1].0, clean[1].1, width, col);
            return;
        }

        let hw = 0.5 * width;
        let n = clean.len();
        let mut seg_dir: Vec<(f64, f64)> = Vec::with_capacity(n - 1);
        for i in 0..(n - 1) {
            let dx = clean[i + 1].0 - clean[i].0;
            let dy = clean[i + 1].1 - clean[i].1;
            let len = dx.hypot(dy).max(1e-9);
            seg_dir.push((dx / len, dy / len));
        }

        let n0 = (-seg_dir[0].1, seg_dir[0].0);
        let mut prev_top = self.push_vert(clean[0].0 + n0.0 * hw, clean[0].1 + n0.1 * hw, col);
        let mut prev_bot = self.push_vert(clean[0].0 - n0.0 * hw, clean[0].1 - n0.1 * hw, col);

        for i in 1..(n - 1) {
            let d0 = seg_dir[i - 1];
            let d1 = seg_dir[i];
            let na = (-d0.1, d0.0);
            let nb = (-d1.1, d1.0);
            let dot = d0.0 * d1.0 + d0.1 * d1.1;

            let mx = na.0 + nb.0;
            let my = na.1 + nb.1;
            let mlen = mx.hypot(my);
            let mut use_miter = false;
            let mut miter_pt = (0.0, 0.0);
            if mlen > 1e-6 && dot > -0.65 {
                let ux = mx / mlen;
                let uy = my / mlen;
                let denom = ux * na.0 + uy * na.1;
                if denom.abs() > 0.35 {
                    let scale = hw / denom;
                    if scale.abs() <= 2.5 * hw {
                        use_miter = true;
                        miter_pt = (ux * scale, uy * scale);
                    }
                }
            }

            if use_miter {
                let cur_top = self.push_vert(clean[i].0 + miter_pt.0, clean[i].1 + miter_pt.1, col);
                let cur_bot = self.push_vert(clean[i].0 - miter_pt.0, clean[i].1 - miter_pt.1, col);
                self.push_tri(prev_top, cur_top, cur_bot);
                self.push_tri(prev_top, cur_bot, prev_bot);
                prev_top = cur_top;
                prev_bot = cur_bot;
            } else {
                let a_top = self.push_vert(clean[i].0 + na.0 * hw, clean[i].1 + na.1 * hw, col);
                let a_bot = self.push_vert(clean[i].0 - na.0 * hw, clean[i].1 - na.1 * hw, col);
                self.push_tri(prev_top, a_top, a_bot);
                self.push_tri(prev_top, a_bot, prev_bot);

                let b_top = self.push_vert(clean[i].0 + nb.0 * hw, clean[i].1 + nb.1 * hw, col);
                let b_bot = self.push_vert(clean[i].0 - nb.0 * hw, clean[i].1 - nb.1 * hw, col);
                let center = self.push_vert(clean[i].0, clean[i].1, col);
                let cross = d0.0 * d1.1 - d0.1 * d1.0;
                if cross >= 0.0 {
                    self.push_tri(center, a_bot, b_bot);
                } else {
                    self.push_tri(center, a_top, b_top);
                }
                prev_top = b_top;
                prev_bot = b_bot;
            }
        }

        let nl = (-seg_dir[n - 2].1, seg_dir[n - 2].0);
        let end_top = self.push_vert(clean[n - 1].0 + nl.0 * hw, clean[n - 1].1 + nl.1 * hw, col);
        let end_bot = self.push_vert(clean[n - 1].0 - nl.0 * hw, clean[n - 1].1 - nl.1 * hw, col);
        self.push_tri(prev_top, end_top, end_bot);
        self.push_tri(prev_top, end_bot, prev_bot);
    }

    fn push_dashed_polyline(
        &mut self,
        pts: &[(f64, f64)],
        width: f64,
        dashes: &[f64],
        col: [f32; 4],
    ) {
        self.push_dashed_polyline_styled(pts, width, dashes, 0.0, None, col);
    }

    fn push_dashed_polyline_styled(
        &mut self,
        pts: &[(f64, f64)],
        width: f64,
        dashes: &[f64],
        dash_offset: f64,
        capstyle: Option<plotato_style::LineCap>,
        col: [f32; 4],
    ) {
        let cycle_len: f64 = dashes
            .iter()
            .map(|&d| if d.is_finite() { d.max(0.1) } else { 0.1 })
            .sum();
        if !cycle_len.is_finite() || cycle_len <= 0.0 {
            return;
        }
        let mut dash_idx = 0usize;
        let mut dash_rem = dashes[0].max(0.1);
        let mut drawing = true;
        let mut cur_run: Vec<(f64, f64)> = Vec::new();
        let clip_box = self.clip_box;

        let advance_dash_phase =
            |mut skip: f64, dash_idx: &mut usize, dash_rem: &mut f64, drawing: &mut bool| {
                skip = skip.rem_euclid(cycle_len);
                while skip > 1e-9 {
                    if skip < *dash_rem {
                        *dash_rem -= skip;
                        break;
                    }
                    skip -= *dash_rem;
                    *dash_idx = (*dash_idx + 1) % dashes.len();
                    *dash_rem = dashes[*dash_idx].max(0.1);
                    *drawing = *dash_idx % 2 == 0;
                }
            };

        if dash_offset.is_finite() && dash_offset.abs() > 1e-9 {
            advance_dash_phase(dash_offset, &mut dash_idx, &mut dash_rem, &mut drawing);
        }

        for seg in pts.windows(2) {
            let (ax, ay) = seg[0];
            let (bx, by) = seg[1];
            if !ax.is_finite() || !ay.is_finite() || !bx.is_finite() || !by.is_finite() {
                continue;
            }
            let total_len = (bx - ax).hypot(by - ay);
            if !total_len.is_finite() || total_len < 1e-6 {
                continue;
            }
            // Clip against expanded figure bounds so extreme outlier coordinates cannot
            // cause millions of off-screen dash iterations.
            let Some((t0, t1)) = clip_segment_to_box(ax, ay, bx, by, clip_box) else {
                if drawing && cur_run.len() >= 2 {
                    self.push_solid_polyline_capped(&cur_run, width, capstyle, col);
                }
                cur_run.clear();
                advance_dash_phase(total_len, &mut dash_idx, &mut dash_rem, &mut drawing);
                continue;
            };

            if t0 > 0.0 {
                if drawing && cur_run.len() >= 2 {
                    self.push_solid_polyline_capped(&cur_run, width, capstyle, col);
                }
                cur_run.clear();
                advance_dash_phase(t0 * total_len, &mut dash_idx, &mut dash_rem, &mut drawing);
            }

            let mut x0 = ax + (bx - ax) * t0;
            let mut y0 = ay + (by - ay) * t0;
            let x1 = ax + (bx - ax) * t1;
            let y1 = ay + (by - ay) * t1;
            let mut seg_rem = (x1 - x0).hypot(y1 - y0);
            if seg_rem >= 1e-6 {
                let ux = (x1 - x0) / seg_rem;
                let uy = (y1 - y0) / seg_rem;

                while seg_rem > 1e-6 {
                    let step = seg_rem.min(dash_rem);
                    let nx = x0 + ux * step;
                    let ny = y0 + uy * step;
                    if drawing {
                        if cur_run.is_empty() {
                            cur_run.push((x0, y0));
                        }
                        cur_run.push((nx, ny));
                    }
                    x0 = nx;
                    y0 = ny;
                    seg_rem -= step;
                    dash_rem -= step;

                    if dash_rem <= 1e-6 {
                        if drawing && cur_run.len() >= 2 {
                            self.push_solid_polyline_capped(&cur_run, width, capstyle, col);
                            cur_run.clear();
                        }
                        dash_idx = (dash_idx + 1) % dashes.len();
                        dash_rem = dashes[dash_idx].max(0.1);
                        drawing = dash_idx % 2 == 0;
                    }
                }
            }

            if t1 < 1.0 {
                if drawing && cur_run.len() >= 2 {
                    self.push_solid_polyline_capped(&cur_run, width, capstyle, col);
                }
                cur_run.clear();
                advance_dash_phase(
                    (1.0 - t1) * total_len,
                    &mut dash_idx,
                    &mut dash_rem,
                    &mut drawing,
                );
            }
        }
        if drawing && cur_run.len() >= 2 {
            self.push_solid_polyline_capped(&cur_run, width, capstyle, col);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_marker(
        &mut self,
        shape: MarkerShape,
        cx: f64,
        cy: f64,
        size_pt: f64,
        fill: Color,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
    ) {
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
                let mut ring = Vec::with_capacity(11);
                for i in 0..10 {
                    let rad = if i % 2 == 0 { r_outer } else { r_inner };
                    let ang = -FRAC_PI_2 + (i as f64) * (PI / 5.0);
                    ring.push((cx + rad * ang.cos(), cy + rad * ang.sin()));
                }
                if has_fill {
                    let center = self.push_vert(cx, cy, fill_col);
                    let first = self.verts.len() as u32;
                    for &(px, py) in &ring {
                        self.push_vert(px, py, fill_col);
                    }
                    for i in 0..10 {
                        let next = (i + 1) % 10;
                        self.push_tri(center, first + i as u32, first + next as u32);
                    }
                }
                if let Some(sc) = stroke_col {
                    ring.push(ring[0]);
                    self.push_solid_polyline(&ring, edgewidth, sc);
                }
            }
            MarkerShape::Hexagon => {
                let rh = r * 1.08;
                let mut pts = Vec::with_capacity(7);
                for i in 0..6 {
                    let ang = -FRAC_PI_6 + (i as f64) * (PI / 3.0);
                    pts.push((cx + rh * ang.cos(), cy + rh * ang.sin()));
                }
                if has_fill {
                    self.push_convex_poly(&pts, fill_col);
                }
                if let Some(sc) = stroke_col {
                    pts.push(pts[0]);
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
                    let mut closed = Vec::with_capacity(ring.len() + 1);
                    closed.extend_from_slice(&ring);
                    closed.push(ring[0]);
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
                    let mut closed = Vec::with_capacity(ring.len() + 1);
                    closed.extend_from_slice(&ring);
                    closed.push(ring[0]);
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
                let mut pts = Vec::with_capacity(6);
                for i in 0..5 {
                    let ang = -FRAC_PI_2 + (i as f64) * (2.0 * PI / 5.0);
                    pts.push((cx + rp * ang.cos(), cy + rp * ang.sin()));
                }
                if has_fill {
                    self.push_convex_poly(&pts, fill_col);
                }
                if let Some(sc) = stroke_col {
                    pts.push(pts[0]);
                    self.push_solid_polyline(&pts, edgewidth, sc);
                }
            }
            MarkerShape::Octagon => {
                let ro = r * 1.05;
                let mut pts = Vec::with_capacity(9);
                for i in 0..8 {
                    let ang =
                        std::f64::consts::FRAC_PI_8 + (i as f64) * std::f64::consts::FRAC_PI_4;
                    pts.push((cx + ro * ang.cos(), cy + ro * ang.sin()));
                }
                if has_fill {
                    self.push_convex_poly(&pts, fill_col);
                }
                if let Some(sc) = stroke_col {
                    pts.push(pts[0]);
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

pub(crate) struct MeshBuilder3D {
    pub verts: Vec<Vertex3D>,
    pub indices: Vec<u32>,
}

impl MeshBuilder3D {
    pub(crate) fn new() -> Self {
        Self {
            verts: Vec::with_capacity(2048),
            indices: Vec::with_capacity(4096),
        }
    }

    #[inline]
    pub(crate) fn idx_pos(&self) -> u32 {
        self.indices.len() as u32
    }

    #[inline]
    pub(crate) fn push_vert(&mut self, pos: Vec3, normal: Vec3, col: [f32; 4]) -> u32 {
        let idx = self.verts.len() as u32;
        self.verts.push(Vertex3D {
            pos: pos.to_array(),
            normal: normal.to_array(),
            color: col,
        });
        idx
    }

    #[inline]
    pub(crate) fn push_tri_idx(&mut self, a: u32, b: u32, c: u32) {
        self.indices.push(a);
        self.indices.push(b);
        self.indices.push(c);
    }

    pub(crate) fn push_line(&mut self, a: Vec3, b: Vec3, col: [f32; 4]) {
        if col[3] <= 0.0 || !a.is_finite() || !b.is_finite() {
            return;
        }
        let ia = self.push_vert(a, Vec3::ZERO, col);
        let ib = self.push_vert(b, Vec3::ZERO, col);
        self.indices.push(ia);
        self.indices.push(ib);
    }

    pub(crate) fn push_quad(
        &mut self,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        normal: Vec3,
        col: [f32; 4],
    ) {
        if col[3] <= 0.0 || !p0.is_finite() || !p1.is_finite() || !p2.is_finite() || !p3.is_finite()
        {
            return;
        }
        let n = if normal.is_finite() {
            normal
        } else {
            Vec3::ZERO
        };
        let i0 = self.push_vert(p0, n, col);
        let i1 = self.push_vert(p1, n, col);
        let i2 = self.push_vert(p2, n, col);
        let i3 = self.push_vert(p3, n, col);
        self.push_tri_idx(i0, i1, i2);
        self.push_tri_idx(i0, i2, i3);
    }

    pub(crate) fn push_icosphere(
        &mut self,
        center: Vec3,
        radius: f32,
        col: [f32; 4],
        subdivide: bool,
    ) {
        if col[3] <= 0.0 || !center.is_finite() || !radius.is_finite() || radius <= 0.0 {
            return;
        }
        let (unit_verts, tris) = if subdivide {
            subdivided_icosphere_template()
        } else {
            icosahedron_template()
        };
        let base = self.verts.len() as u32;
        for &n in unit_verts {
            self.push_vert(center + n * radius, n, col);
        }
        for &[a, b, c] in tris {
            self.push_tri_idx(base + a, base + b, base + c);
        }
    }
}

fn icosahedron_template() -> (&'static [Vec3], &'static [[u32; 3]]) {
    use std::sync::OnceLock;
    static ICO: OnceLock<(Vec<Vec3>, Vec<[u32; 3]>)> = OnceLock::new();
    let (v, t) = ICO.get_or_init(build_icosahedron);
    (v.as_slice(), t.as_slice())
}

fn subdivided_icosphere_template() -> (&'static [Vec3], &'static [[u32; 3]]) {
    use std::sync::OnceLock;
    static SUB_ICO: OnceLock<(Vec<Vec3>, Vec<[u32; 3]>)> = OnceLock::new();
    let (v, t) = SUB_ICO.get_or_init(|| {
        let (mut verts, tris) = build_icosahedron();
        let mut mid_cache = std::collections::HashMap::<(u32, u32), u32>::new();
        let mut out_tris = Vec::with_capacity(tris.len() * 4);
        let mut get_mid = |a: u32, b: u32, verts: &mut Vec<Vec3>| -> u32 {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&idx) = mid_cache.get(&key) {
                return idx;
            }
            let mid = (verts[a as usize] + verts[b as usize]).normalize();
            let idx = verts.len() as u32;
            verts.push(mid);
            mid_cache.insert(key, idx);
            idx
        };
        for [a, b, c] in tris {
            let ab = get_mid(a, b, &mut verts);
            let bc = get_mid(b, c, &mut verts);
            let ca = get_mid(c, a, &mut verts);
            out_tris.push([a, ab, ca]);
            out_tris.push([b, bc, ab]);
            out_tris.push([c, ca, bc]);
            out_tris.push([ab, bc, ca]);
        }
        (verts, out_tris)
    });
    (v.as_slice(), t.as_slice())
}

fn build_icosahedron() -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let t = (1.0 + 5.0_f32.sqrt()) * 0.5;
    let raw = [
        Vec3::new(-1.0, t, 0.0),
        Vec3::new(1.0, t, 0.0),
        Vec3::new(-1.0, -t, 0.0),
        Vec3::new(1.0, -t, 0.0),
        Vec3::new(0.0, -1.0, t),
        Vec3::new(0.0, 1.0, t),
        Vec3::new(0.0, -1.0, -t),
        Vec3::new(0.0, 1.0, -t),
        Vec3::new(t, 0.0, -1.0),
        Vec3::new(t, 0.0, 1.0),
        Vec3::new(-t, 0.0, -1.0),
        Vec3::new(-t, 0.0, 1.0),
    ];
    let verts = raw.into_iter().map(|v| v.normalize()).collect();
    let tris = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    (verts, tris)
}

pub(crate) struct DataMapper2D<'a> {
    pub plot_box: Rect,
    pub x_bounds: (f64, f64),
    pub y_bounds: (f64, f64),
    pub xscale: &'a ScaleKind,
    pub yscale: &'a ScaleKind,
    pub invert_x: bool,
    pub invert_y: bool,
}

impl<'a> DataMapper2D<'a> {
    #[inline]
    pub(crate) fn map_x(&self, x: f64) -> f64 {
        let mut t = scale_normalize(x, self.x_bounds.0, self.x_bounds.1, self.xscale);
        if self.invert_x {
            t = 1.0 - t;
        }
        self.plot_box.x + t * self.plot_box.width
    }

    #[inline]
    pub(crate) fn map_y(&self, y: f64) -> f64 {
        let mut t = scale_normalize(y, self.y_bounds.0, self.y_bounds.1, self.yscale);
        if self.invert_y {
            t = 1.0 - t;
        }
        self.plot_box.y + (1.0 - t) * self.plot_box.height
    }

    #[inline]
    pub(crate) fn map_point(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        let px = self.map_x(x);
        let py = self.map_y(y);
        if px.is_finite() && py.is_finite() {
            Some((px, py))
        } else {
            None
        }
    }
}

pub(crate) struct Mapper3D<'a> {
    pub cam: &'a Camera3D,
    pub pb_x: f64,
    pub pb_y: f64,
    pub pb_w: f64,
    pub pb_h: f64,
    pub x_bounds: (f64, f64),
    pub y_bounds: (f64, f64),
    pub z_bounds: (f64, f64),
    pub xscale: &'a ScaleKind,
    pub yscale: &'a ScaleKind,
    pub zscale: &'a ScaleKind,
    pub invert_x: bool,
    pub invert_y: bool,
}

impl<'a> Mapper3D<'a> {
    #[inline]
    pub(super) fn norm_x(&self, x: f64) -> Option<f32> {
        let mut nx = scale_normalize(x, self.x_bounds.0, self.x_bounds.1, self.xscale);
        if !nx.is_finite() {
            return None;
        }
        if self.invert_x {
            nx = 1.0 - nx;
        }
        Some((nx - 0.5) as f32)
    }

    #[inline]
    pub(super) fn norm_y(&self, y: f64) -> Option<f32> {
        let mut ny = scale_normalize(y, self.y_bounds.0, self.y_bounds.1, self.yscale);
        if !ny.is_finite() {
            return None;
        }
        if self.invert_y {
            ny = 1.0 - ny;
        }
        Some((ny - 0.5) as f32)
    }

    #[inline]
    pub(super) fn norm_z(&self, z: f64) -> Option<f32> {
        let nz = scale_normalize(z, self.z_bounds.0, self.z_bounds.1, self.zscale);
        if !nz.is_finite() {
            return None;
        }
        Some((nz - 0.5) as f32)
    }

    #[inline]
    pub(super) fn to_norm(&self, x: f64, y: f64, z: f64) -> Option<Vec3> {
        Some(Vec3::new(self.norm_x(x)?, self.norm_y(y)?, self.norm_z(z)?))
    }

    #[inline]
    pub(super) fn project_norm(&self, p: Vec3) -> [f64; 3] {
        self.cam
            .project_normalized(p, self.pb_x, self.pb_y, self.pb_w, self.pb_h)
    }
}

pub(crate) fn resolve_vmin_vmax(
    values: &[f64],
    vmin: Option<f64>,
    vmax: Option<f64>,
) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        lo = 0.0;
        hi = 1.0;
    }
    (
        vmin.filter(|v| v.is_finite()).unwrap_or(lo),
        vmax.filter(|v| v.is_finite()).unwrap_or(hi),
    )
}

/// Liang-Barsky segment clipping against `(xmin, ymin, xmax, ymax)`.
fn clip_segment_to_box(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    bounds: (f64, f64, f64, f64),
) -> Option<(f64, f64)> {
    let (xmin, ymin, xmax, ymax) = bounds;
    let dx = x1 - x0;
    let dy = y1 - y0;
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;

    let checks = [
        (-dx, x0 - xmin),
        (dx, xmax - x0),
        (-dy, y0 - ymin),
        (dy, ymax - y0),
    ];
    for (p, q) in checks {
        if p.abs() < 1e-18 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    if t0 > t1 { None } else { Some((t0, t1)) }
}
