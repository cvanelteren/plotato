//! Fast 2D & 3D geometry tessellator producing flat vertex/index buffers for `wgpu`.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_6, PI};

use glam::Vec3;
use megaplot_core::{
    AxesProjection, AxesSpec, BoxGroupData, Camera3D, ColorNorm, FigureSpec, Interpolation,
    LegendSwatchKind, RenderOptions, ScaleKind, SeriesSpec, Side, StepMode, ViolinGroupData,
    compute_box_stats, compute_contours, compute_histogram, compute_violin_stats, scale_normalize,
};
use megaplot_geo::project_lonlat;
use megaplot_layout::{AxesLayout, ColorbarLayout, LayoutResult, LegendLayout, PositionedText, Rect};
use megaplot_style::{
    Color, Colormap, FontWeight, LineStyle, MarkerShape, TextAlign, Theme, TickDirection,
    estimate_text_size, pt_to_px,
};

use crate::WgpuError;
use crate::context::{MarkerInstance, Vertex2D, Vertex3D, marker_shape_id};
use crate::scene::{DrawBatch2D, DrawBatch3D, DrawBatchMarkers, SceneCache, SceneItem};
use crate::tessellate_v2;
use crate::text::TextLabel;

#[inline]
pub(crate) fn color_to_arr(c: Color, extra_alpha: f32) -> [f32; 4] {
    let r = if c.r.is_finite() { c.r.clamp(0.0, 1.0) } else { 0.0 };
    let g = if c.g.is_finite() { c.g.clamp(0.0, 1.0) } else { 0.0 };
    let b = if c.b.is_finite() { c.b.clamp(0.0, 1.0) } else { 0.0 };
    let a = if c.a.is_finite() && extra_alpha.is_finite() {
        (c.a * extra_alpha).clamp(0.0, 1.0)
    } else {
        0.0
    };
    [r, g, b, a]
}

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

    pub(crate) fn push_quad(&mut self, p0: (f64, f64), p1: (f64, f64), p2: (f64, f64), p3: (f64, f64), col: [f32; 4]) {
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

    pub(crate) fn push_rect_outline(&mut self, x: f64, y: f64, w: f64, h: f64, lw: f64, col: [f32; 4]) {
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
        if pts.len() < 3 || col[3] <= 0.0 || pts.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite()) {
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

    pub(crate) fn push_line_segment(&mut self, x0: f64, y0: f64, x1: f64, y1: f64, width: f64, col: [f32; 4]) {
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

    /// Tessellate a continuous polyline with miter/bevel joins (zero self-overlap) and optional dashes.
    pub(crate) fn push_polyline(&mut self, pts: &[(f64, f64)], width: f64, linestyle: LineStyle, col: [f32; 4]) {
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

    fn push_dashed_polyline(&mut self, pts: &[(f64, f64)], width: f64, dashes: &[f64], col: [f32; 4]) {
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
                skip %= cycle_len;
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
                    self.push_solid_polyline(&cur_run, width, col);
                }
                cur_run.clear();
                advance_dash_phase(total_len, &mut dash_idx, &mut dash_rem, &mut drawing);
                continue;
            };

            if t0 > 0.0 {
                if drawing && cur_run.len() >= 2 {
                    self.push_solid_polyline(&cur_run, width, col);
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
                            self.push_solid_polyline(&cur_run, width, col);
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
                    self.push_solid_polyline(&cur_run, width, col);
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
            self.push_solid_polyline(&cur_run, width, col);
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
        let stroke_col = edgecolor.and_then(|ec| {
            let arr = color_to_arr(ec, alpha);
            if edgewidth > 0.0 && arr[3] > 0.0 {
                Some(arr)
            } else {
                None
            }
        });
        if !has_fill && stroke_col.is_none() {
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
                let pts = [(cx, cy - rt), (cx + dx, cy + dy_bot), (cx - dx, cy + dy_bot)];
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
                let pts = [(cx, cy + rt), (cx + dx, cy - dy_top), (cx - dx, cy - dy_top)];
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
                let col = if has_fill { fill_col } else { stroke_col.unwrap_or(fill_col) };
                self.push_line_segment(cx - r, cy, cx + r, cy, sw, col);
                self.push_line_segment(cx, cy - r, cx, cy + r, sw, col);
            }
            MarkerShape::Cross => {
                let d = r * 0.78;
                let sw = (r * 0.45).max(edgewidth).max(0.8);
                let col = if has_fill { fill_col } else { stroke_col.unwrap_or(fill_col) };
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

    pub(crate) fn push_quad(&mut self, p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, normal: Vec3, col: [f32; 4]) {
        if col[3] <= 0.0
            || !p0.is_finite()
            || !p1.is_finite()
            || !p2.is_finite()
            || !p3.is_finite()
        {
            return;
        }
        let n = if normal.is_finite() { normal } else { Vec3::ZERO };
        let i0 = self.push_vert(p0, n, col);
        let i1 = self.push_vert(p1, n, col);
        let i2 = self.push_vert(p2, n, col);
        let i3 = self.push_vert(p3, n, col);
        self.push_tri_idx(i0, i1, i2);
        self.push_tri_idx(i0, i2, i3);
    }

    pub(crate) fn push_icosphere(&mut self, center: Vec3, radius: f32, col: [f32; 4], subdivide: bool) {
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
    fn norm_x(&self, x: f64) -> Option<f32> {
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
    fn norm_y(&self, y: f64) -> Option<f32> {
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
    fn norm_z(&self, z: f64) -> Option<f32> {
        let nz = scale_normalize(z, self.z_bounds.0, self.z_bounds.1, self.zscale);
        if !nz.is_finite() {
            return None;
        }
        Some((nz - 0.5) as f32)
    }

    #[inline]
    fn to_norm(&self, x: f64, y: f64, z: f64) -> Option<Vec3> {
        Some(Vec3::new(
            self.norm_x(x)?,
            self.norm_y(y)?,
            self.norm_z(z)?,
        ))
    }

    #[inline]
    fn project_norm(&self, p: Vec3) -> [f64; 3] {
        self.cam
            .project_normalized(p, self.pb_x, self.pb_y, self.pb_w, self.pb_h)
    }
}

pub(crate) fn resolve_vmin_vmax(values: &[f64], vmin: Option<f64>, vmax: Option<f64>) -> (f64, f64) {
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
    if t0 > t1 {
        None
    } else {
        Some((t0, t1))
    }
}

pub(crate) struct SceneBuilder<'a> {
    pub b2: MeshBuilder2D,
    pub b3: MeshBuilder3D,
    pub marker_instances: Vec<MarkerInstance>,
    pub items: Vec<SceneItem>,
    pub labels: Vec<TextLabel>,
    pub theme: &'a Theme,
    pub options: &'a RenderOptions,
    cur_2d_start: u32,
    cur_2d_scissor: Option<Rect>,
}

impl<'a> SceneBuilder<'a> {
    fn new(fig_width_pt: f64, fig_height_pt: f64, theme: &'a Theme, options: &'a RenderOptions) -> Self {
        Self {
            b2: MeshBuilder2D::new(fig_width_pt, fig_height_pt),
            b3: MeshBuilder3D::new(),
            marker_instances: Vec::new(),
            items: Vec::new(),
            labels: Vec::new(),
            theme,
            options,
            cur_2d_start: 0,
            cur_2d_scissor: None,
        }
    }

    pub(crate) fn begin_2d(&mut self, scissor: Option<Rect>) {
        if self.cur_2d_scissor != scissor {
            self.flush_2d();
            self.cur_2d_scissor = scissor;
            self.cur_2d_start = self.b2.idx_pos();
        }
    }

    pub(crate) fn flush_2d(&mut self) {
        let end_idx = self.b2.idx_pos();
        if end_idx > self.cur_2d_start {
            self.items.push(SceneItem::Batch2D(DrawBatch2D {
                scissor: self.cur_2d_scissor,
                index_range: self.cur_2d_start..end_idx,
            }));
        }
        self.cur_2d_start = end_idx;
    }

    pub(crate) fn push_marker_instances(&mut self, scissor: Option<Rect>, start: u32, end: u32) {
        if end <= start {
            return;
        }
        self.flush_2d();
        if let Some(SceneItem::BatchMarkers(prev)) = self.items.last_mut()
            && prev.scissor == scissor
            && prev.instance_range.end == start
        {
            prev.instance_range.end = end;
        } else {
            self.items.push(SceneItem::BatchMarkers(DrawBatchMarkers {
                scissor,
                instance_range: start..end,
            }));
        }
        self.cur_2d_scissor = scissor;
        self.cur_2d_start = self.b2.idx_pos();
    }
}

/// Build a complete `SceneCache` from `FigureSpec`, `LayoutResult`, and `RenderOptions`.
pub fn build_scene(
    spec: &FigureSpec,
    layout: &LayoutResult,
    options: &RenderOptions,
) -> Result<SceneCache, WgpuError> {
    let mut sb = SceneBuilder::new(
        layout.figure_width_pt,
        layout.figure_height_pt,
        &spec.theme,
        options,
    );

    for al in &layout.axes {
        let Some(ax) = spec.axes_ref(al.axes_id) else {
            continue;
        };
        tessellate_axes_recursive(&mut sb, ax, al)?;
    }

    // Colorbars & Legends (unclipped)
    sb.begin_2d(None);
    for cb in &layout.colorbars {
        tessellate_colorbar(&mut sb.b2, &mut sb.labels, cb, sb.theme)?;
    }
    for leg in &layout.legends {
        tessellate_legend(&mut sb.b2, &mut sb.labels, leg, sb.theme);
    }
    sb.flush_2d();

    for span in &layout.span_labels {
        push_positioned_label(&mut sb.labels, span);
    }
    if let Some(sup) = &layout.suptitle {
        push_positioned_label(&mut sb.labels, sup);
    }

    Ok(SceneCache {
        fig_width_pt: layout.figure_width_pt,
        fig_height_pt: layout.figure_height_pt,
        clear_color: spec.theme.figure_facecolor,
        default_msaa: options.msaa,
        vertices_2d: sb.b2.verts,
        indices_2d: sb.b2.indices,
        marker_instances: sb.marker_instances,
        vertices_3d: sb.b3.verts,
        indices_3d: sb.b3.indices,
        items: sb.items,
        labels: sb.labels,
    })
}

fn tessellate_axes_recursive(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
) -> Result<(), WgpuError> {
    match &ax.projection {
        AxesProjection::Cartesian2D => {
            tessellate_axes_2d(sb, ax, al)?;
        }
        AxesProjection::ThreeD(cam) => {
            tessellate_axes_3d(sb, ax, al, cam)?;
        }
        AxesProjection::Polar => {
            tessellate_v2::tessellate_axes_polar(sb, ax, al)?;
        }
        AxesProjection::Geo {
            projection,
            show_coastlines,
            show_graticules,
            ocean_color,
            land_color,
        } => {
            tessellate_v2::tessellate_axes_geo(
                sb,
                ax,
                al,
                *projection,
                *show_coastlines,
                *show_graticules,
                *ocean_color,
                *land_color,
            )?;
        }
        AxesProjection::Globe3D {
            camera,
            show_coastlines,
            show_graticules,
            ocean_color,
            land_color,
        } => {
            tessellate_v2::tessellate_axes_globe3d(
                sb,
                ax,
                al,
                camera,
                *show_coastlines,
                *show_graticules,
                *ocean_color,
                *land_color,
            )?;
        }
    }

    collect_annotations(&mut sb.labels, ax, al, sb.theme);
    if let Some(t) = &al.title {
        push_positioned_label(&mut sb.labels, t);
    }
    if let Some(a) = &al.abc_label {
        push_positioned_label(&mut sb.labels, a);
    }
    if let Some(xl) = &al.xlabel {
        push_positioned_label(&mut sb.labels, xl);
    }
    if let Some(yl) = &al.ylabel {
        push_positioned_label(&mut sb.labels, yl);
    }

    for (panel_spec, panel_layout) in ax.panels.iter().zip(al.panels.iter()) {
        tessellate_axes_recursive(sb, &panel_spec.axes, &panel_layout.axes)?;
    }

    Ok(())
}

pub(crate) fn push_positioned_label(labels: &mut Vec<TextLabel>, pt: &PositionedText) {
    if pt.text.is_empty() {
        return;
    }
    labels.push(TextLabel {
        text: pt.text.clone(),
        x_pt: pt.x,
        y_pt: pt.y,
        font_size_pt: pt.font_size,
        weight: pt.weight,
        color: pt.color,
        align: pt.align,
        rotation_deg: pt.rotation_deg,
    });
}

fn collect_annotations(labels: &mut Vec<TextLabel>, ax: &AxesSpec, al: &AxesLayout, theme: &Theme) {
    let collect_for_axes = |labels: &mut Vec<TextLabel>,
                            target_ax: &AxesSpec,
                            x_bounds: (f64, f64),
                            y_bounds: (f64, f64)| {
        if target_ax.annotations.is_empty() {
            return;
        }
        let mapper = DataMapper2D {
            plot_box: al.plot_box,
            x_bounds,
            y_bounds,
            xscale: &target_ax.config.xscale,
            yscale: &target_ax.config.yscale,
            invert_x: target_ax.config.invert_x,
            invert_y: target_ax.config.invert_y,
        };
        let polar_mapper = tessellate_v2::PolarMapper::new(al.plot_box, al.y_bounds);
        for ann in &target_ax.annotations {
            if ann.text.is_empty() {
                continue;
            }
            let pos = if ann.in_axes_fraction {
                Some((
                    al.plot_box.x + ann.x * al.plot_box.width,
                    al.plot_box.y + (1.0 - ann.y) * al.plot_box.height,
                ))
            } else {
                match &target_ax.projection {
                    AxesProjection::Cartesian2D => mapper.map_point(ann.x, ann.y),
                    AxesProjection::Polar => polar_mapper.map_polar(ann.x, ann.y),
                    AxesProjection::Geo { projection, .. } => {
                        project_lonlat(ann.x, ann.y, *projection).and_then(|[mx, my]| {
                            let geo_mapper = DataMapper2D {
                                plot_box: al.plot_box,
                                x_bounds: al.x_bounds,
                                y_bounds: al.y_bounds,
                                xscale: &ScaleKind::Linear,
                                yscale: &ScaleKind::Linear,
                                invert_x: target_ax.config.invert_x,
                                invert_y: target_ax.config.invert_y,
                            };
                            geo_mapper.map_point(mx, my)
                        })
                    }
                    AxesProjection::ThreeD(_) | AxesProjection::Globe3D { .. } => None,
                }
            };
            if let Some((px, py)) = pos {
                labels.push(TextLabel {
                    text: ann.text.clone(),
                    x_pt: px,
                    y_pt: py,
                    font_size_pt: ann.font_size.unwrap_or(theme.font_size),
                    weight: FontWeight::Normal,
                    color: ann.color.unwrap_or(theme.label_color),
                    align: ann.align,
                    rotation_deg: 0.0,
                });
            }
        }
    };

    collect_for_axes(labels, ax, al.x_bounds, al.y_bounds);
    if let (Some(tx), Some(tl)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        collect_for_axes(labels, tx, al.x_bounds, tl.bounds);
    }
    if let (Some(ty), Some(tl)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        collect_for_axes(labels, ty, tl.bounds, al.y_bounds);
    }
}

fn tessellate_axes_2d(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let theme = sb.theme;
    let is_pie_only =
        !ax.series.is_empty() && ax.series.iter().all(|s| matches!(s, SeriesSpec::Pie { .. }));

    let mapper = DataMapper2D {
        plot_box: pb,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    };

    // 1. Axes background + clipped grid + clipped data series + patches + twin series
    sb.begin_2d(Some(pb));
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    sb.b2
        .push_rect(pb.x, pb.y, pb.width, pb.height, color_to_arr(bg, 1.0));

    let show_grid_x = !is_pie_only && ax.config.grid_x.unwrap_or(theme.axes_grid);
    let show_grid_y = !is_pie_only && ax.config.grid_y.unwrap_or(theme.axes_grid);
    if (show_grid_x || show_grid_y)
        && theme.grid_linestyle != LineStyle::None
        && theme.grid_alpha > 0.0
        && theme.grid_linewidth > 0.0
    {
        let grid_col = color_to_arr(theme.grid_color, theme.grid_alpha);
        let grid_lw = theme.grid_linewidth;
        if show_grid_x {
            for t in &al.x_ticks.major {
                let px = mapper.map_x(t.value);
                if px.is_finite() && px >= pb.x - 0.5 && px <= pb.right() + 0.5 {
                    sb.b2.push_polyline(
                        &[(px, pb.y), (px, pb.bottom())],
                        grid_lw,
                        theme.grid_linestyle,
                        grid_col,
                    );
                }
            }
        }
        if show_grid_y {
            for t in &al.y_ticks.major {
                let py = mapper.map_y(t.value);
                if py.is_finite() && py >= pb.y - 0.5 && py <= pb.bottom() + 0.5 {
                    sb.b2.push_polyline(
                        &[(pb.x, py), (pb.right(), py)],
                        grid_lw,
                        theme.grid_linestyle,
                        grid_col,
                    );
                }
            }
        }
    }

    if !ax.series.is_empty() {
        let mut order: Vec<usize> = (0..ax.series.len()).collect();
        order.sort_by_key(|&i| series_zorder(&ax.series[i]));
        for idx in order {
            tessellate_series_2d(sb, &ax.series[idx], &mapper, &ax.config.color_norm)?;
        }
    }
    if !ax.patches.is_empty() {
        tessellate_v2::tessellate_patches_2d(sb, &ax.patches, &mapper);
    }

    // Twin X series & patches (shares host X, uses twin Y bounds)
    let twin_x_mapper = if let (Some(tx), Some(tl)) = (ax.twin_x.as_deref(), al.twin_x.as_deref())
    {
        let tm = DataMapper2D {
            plot_box: pb,
            x_bounds: al.x_bounds,
            y_bounds: tl.bounds,
            xscale: &ax.config.xscale,
            yscale: &tx.config.yscale,
            invert_x: ax.config.invert_x,
            invert_y: tx.config.invert_y,
        };
        if !tx.series.is_empty() {
            let mut order: Vec<usize> = (0..tx.series.len()).collect();
            order.sort_by_key(|&i| series_zorder(&tx.series[i]));
            for idx in order {
                tessellate_series_2d(sb, &tx.series[idx], &tm, &tx.config.color_norm)?;
            }
        }
        if !tx.patches.is_empty() {
            tessellate_v2::tessellate_patches_2d(sb, &tx.patches, &tm);
        }
        Some(tm.y_bounds)
    } else {
        None
    };

    // Twin Y series & patches (shares host Y, uses twin X bounds)
    let twin_y_mapper = if let (Some(ty), Some(tl)) = (ax.twin_y.as_deref(), al.twin_y.as_deref())
    {
        let tm = DataMapper2D {
            plot_box: pb,
            x_bounds: tl.bounds,
            y_bounds: al.y_bounds,
            xscale: &ty.config.xscale,
            yscale: &ax.config.yscale,
            invert_x: ty.config.invert_x,
            invert_y: ax.config.invert_y,
        };
        if !ty.series.is_empty() {
            let mut order: Vec<usize> = (0..ty.series.len()).collect();
            order.sort_by_key(|&i| series_zorder(&ty.series[i]));
            for idx in order {
                tessellate_series_2d(sb, &ty.series[idx], &tm, &ty.config.color_norm)?;
            }
        }
        if !ty.patches.is_empty() {
            tessellate_v2::tessellate_patches_2d(sb, &ty.patches, &tm);
        }
        Some(tm.x_bounds)
    } else {
        None
    };

    sb.flush_2d();

    // 2. Spines & ticks (unclipped so outward ticks & spine caps draw cleanly)
    sb.begin_2d(None);
    if !is_pie_only {
        let spines = ax.config.spines.unwrap_or(theme.axes_spines);
        let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
        let edge_lw = theme.axes_linewidth;
        let hw = 0.5 * edge_lw;
        if edge_lw > 0.0 && edge_col[3] > 0.0 {
            if spines.left {
                sb.b2
                    .push_line_segment(pb.x, pb.y - hw, pb.x, pb.bottom() + hw, edge_lw, edge_col);
            }
            if spines.bottom {
                sb.b2.push_line_segment(
                    pb.x - hw,
                    pb.bottom(),
                    pb.right() + hw,
                    pb.bottom(),
                    edge_lw,
                    edge_col,
                );
            }
            if spines.top {
                sb.b2
                    .push_line_segment(pb.x - hw, pb.y, pb.right() + hw, pb.y, edge_lw, edge_col);
            }
            if spines.right {
                sb.b2.push_line_segment(
                    pb.right(),
                    pb.y - hw,
                    pb.right(),
                    pb.bottom() + hw,
                    edge_lw,
                    edge_col,
                );
            }
        }

        let tick_out = match theme.tick_direction {
            TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
            TickDirection::In => 0.0,
        };
        let tick_col = color_to_arr(theme.tick_color, 1.0);

        for t in &al.x_ticks.major {
            let px = mapper.map_x(t.value);
            if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                continue;
            }
            let (y1, y2) =
                tick_endpoints(pb.bottom(), theme.tick_major_size, theme.tick_direction, true);
            sb.b2
                .push_line_segment(px, y1, px, y2, theme.tick_major_width, tick_col);

            if al.show_x_ticklabels && !t.label.is_empty() {
                let (_, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
                let rot = ax.config.tick_rotation_x;
                let cos_t = rot.to_radians().cos().abs();
                let anchor_y = pb.bottom() + tick_out + theme.tick_major_pad + 0.5 * th * cos_t;
                let align = if rot > 1e-6 {
                    TextAlign::Left
                } else if rot < -1e-6 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                sb.labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: px,
                    y_pt: anchor_y,
                    font_size_pt: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: theme.tick_color,
                    align,
                    rotation_deg: rot,
                });
            }
        }

        if ax.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible) {
            for &mv in &al.x_ticks.minor {
                let px = mapper.map_x(mv);
                if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                    continue;
                }
                let (y1, y2) =
                    tick_endpoints(pb.bottom(), theme.tick_minor_size, theme.tick_direction, true);
                sb.b2
                    .push_line_segment(px, y1, px, y2, theme.tick_minor_width, tick_col);
            }
        }

        for t in &al.y_ticks.major {
            let py = mapper.map_y(t.value);
            if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                continue;
            }
            let (x1, x2) =
                tick_endpoints(pb.x, theme.tick_major_size, theme.tick_direction, false);
            sb.b2
                .push_line_segment(x1, py, x2, py, theme.tick_major_width, tick_col);

            if al.show_y_ticklabels && !t.label.is_empty() {
                let label_x = pb.x - tick_out - theme.tick_major_pad;
                sb.labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: label_x,
                    y_pt: py,
                    font_size_pt: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: theme.tick_color,
                    align: TextAlign::Right,
                    rotation_deg: 0.0,
                });
            }
        }

        if ax.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible) {
            for &mv in &al.y_ticks.minor {
                let py = mapper.map_y(mv);
                if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                    continue;
                }
                let (x1, x2) =
                    tick_endpoints(pb.x, theme.tick_minor_size, theme.tick_direction, false);
                sb.b2
                    .push_line_segment(x1, py, x2, py, theme.tick_minor_width, tick_col);
            }
        }
    }

    if let (Some(tx), Some(tl), Some(yb)) =
        (ax.twin_x.as_deref(), al.twin_x.as_deref(), twin_x_mapper)
    {
        let tm = DataMapper2D {
            plot_box: pb,
            x_bounds: al.x_bounds,
            y_bounds: yb,
            xscale: &ax.config.xscale,
            yscale: &tx.config.yscale,
            invert_x: ax.config.invert_x,
            invert_y: tx.config.invert_y,
        };
        tessellate_v2::tessellate_twin_x_chrome(sb, pb, tx, tl, &tm);
    }

    if let (Some(ty), Some(tl), Some(xb)) =
        (ax.twin_y.as_deref(), al.twin_y.as_deref(), twin_y_mapper)
    {
        let tm = DataMapper2D {
            plot_box: pb,
            x_bounds: xb,
            y_bounds: al.y_bounds,
            xscale: &ty.config.xscale,
            yscale: &ax.config.yscale,
            invert_x: ty.config.invert_x,
            invert_y: ax.config.invert_y,
        };
        tessellate_v2::tessellate_twin_y_chrome(sb, pb, ty, tl, &tm);
    }

    sb.flush_2d();

    Ok(())
}

pub(crate) fn tick_endpoints(pos: f64, size: f64, dir: TickDirection, positive_outward: bool) -> (f64, f64) {
    let sign = if positive_outward { 1.0 } else { -1.0 };
    match dir {
        TickDirection::Out => (pos, pos + sign * size),
        TickDirection::In => (pos - sign * size, pos),
        TickDirection::InOut => (pos - 0.5 * sign * size, pos + 0.5 * sign * size),
    }
}

pub(crate) fn series_zorder(s: &SeriesSpec) -> i32 {
    match s {
        SeriesSpec::Line { zorder, .. }
        | SeriesSpec::Scatter { zorder, .. }
        | SeriesSpec::Bar { zorder, .. }
        | SeriesSpec::Histogram { zorder, .. }
        | SeriesSpec::BoxPlot { zorder, .. }
        | SeriesSpec::ViolinPlot { zorder, .. }
        | SeriesSpec::FillBetween { zorder, .. }
        | SeriesSpec::ErrorBar { zorder, .. }
        | SeriesSpec::Image { zorder, .. }
        | SeriesSpec::QuadMesh { zorder, .. }
        | SeriesSpec::Contour { zorder, .. }
        | SeriesSpec::Quiver { zorder, .. }
        | SeriesSpec::HexBin { zorder, .. }
        | SeriesSpec::Stem { zorder, .. }
        | SeriesSpec::Pie { zorder, .. }
        | SeriesSpec::StreamPlot { zorder, .. } => *zorder,
        SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => 0,
    }
}

fn tessellate_series_2d(
    sb: &mut SceneBuilder<'_>,
    series: &SeriesSpec,
    mapper: &DataMapper2D<'_>,
    color_norm: &ColorNorm,
) -> Result<(), WgpuError> {
    let theme = sb.theme;
    match series {
        SeriesSpec::Line {
            x,
            y,
            color,
            linewidth,
            linestyle,
            marker,
            markersize,
            alpha,
            step,
            ..
        } => {
            tessellate_line(
                sb,
                x,
                y,
                *color,
                *linewidth,
                *linestyle,
                *marker,
                *markersize,
                *alpha,
                *step,
                mapper,
            );
        }
        SeriesSpec::Scatter {
            x,
            y,
            sizes,
            color,
            c_values,
            colormap,
            vmin,
            vmax,
            marker,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            tessellate_scatter(
                sb,
                x,
                y,
                sizes,
                *color,
                c_values.as_deref(),
                colormap.as_deref(),
                *vmin,
                *vmax,
                color_norm,
                *marker,
                *edgecolor,
                *edgewidth,
                *alpha,
                mapper,
            )?;
        }
        SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            width,
            horizontal,
            color,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            tessellate_bar(
                &mut sb.b2,
                positions,
                heights,
                bottoms.as_deref(),
                *width,
                *horizontal,
                *color,
                *edgecolor,
                *edgewidth,
                *alpha,
                mapper,
            );
        }
        SeriesSpec::Histogram {
            values,
            bins,
            range,
            density,
            cumulative,
            horizontal,
            color,
            edgecolor,
            alpha,
            ..
        } => {
            tessellate_histogram(
                &mut sb.b2,
                values,
                *bins,
                *range,
                *density,
                *cumulative,
                *horizontal,
                *color,
                *edgecolor,
                *alpha,
                mapper,
                theme,
            );
        }
        SeriesSpec::BoxPlot {
            groups,
            positions,
            width,
            horizontal,
            show_fliers,
            show_means,
            color,
            edgecolor,
            alpha,
            ..
        } => {
            tessellate_boxplot(
                &mut sb.b2,
                groups,
                positions,
                *width,
                *horizontal,
                *show_fliers,
                *show_means,
                *color,
                *edgecolor,
                *alpha,
                mapper,
                theme,
            );
        }
        SeriesSpec::ViolinPlot {
            groups,
            positions,
            width,
            horizontal,
            show_box,
            show_median,
            color,
            edgecolor,
            alpha,
            ..
        } => {
            tessellate_violinplot(
                &mut sb.b2,
                groups,
                positions,
                *width,
                *horizontal,
                *show_box,
                *show_median,
                *color,
                *edgecolor,
                *alpha,
                mapper,
                theme,
            );
        }
        SeriesSpec::FillBetween {
            x,
            y1,
            y2,
            color,
            alpha,
            edgecolor,
            edgewidth,
            ..
        } => {
            tessellate_fill_between(
                &mut sb.b2,
                x,
                y1,
                y2,
                *color,
                *alpha,
                *edgecolor,
                *edgewidth,
                mapper,
            );
        }
        SeriesSpec::ErrorBar {
            x,
            y,
            xerr,
            yerr,
            color,
            linewidth,
            capsize,
            marker,
            markersize,
            alpha,
            ..
        } => {
            tessellate_errorbar(
                &mut sb.b2,
                x,
                y,
                xerr.as_deref(),
                yerr.as_deref(),
                *color,
                *linewidth,
                *capsize,
                *marker,
                *markersize,
                *alpha,
                mapper,
            );
        }
        SeriesSpec::Image {
            data,
            nrows,
            ncols,
            extent,
            colormap,
            vmin,
            vmax,
            origin_lower,
            interpolation,
            alpha,
            ..
        } => {
            tessellate_image(
                &mut sb.b2,
                data,
                *nrows,
                *ncols,
                *extent,
                colormap,
                *vmin,
                *vmax,
                color_norm,
                *origin_lower,
                *interpolation,
                *alpha,
                mapper,
            )?;
        }
        SeriesSpec::QuadMesh {
            x_edges,
            y_edges,
            z,
            nrows,
            ncols,
            colormap,
            vmin,
            vmax,
            alpha,
            ..
        } => {
            tessellate_quadmesh(
                &mut sb.b2,
                x_edges,
                y_edges,
                z,
                *nrows,
                *ncols,
                colormap,
                *vmin,
                *vmax,
                color_norm,
                *alpha,
                mapper,
            )?;
        }
        SeriesSpec::Contour {
            x,
            y,
            z,
            nrows,
            ncols,
            levels,
            filled,
            colormap,
            vmin,
            vmax,
            linewidth,
            alpha,
            ..
        } => {
            tessellate_contour(
                &mut sb.b2,
                x,
                y,
                z,
                *nrows,
                *ncols,
                levels,
                *filled,
                colormap,
                *vmin,
                *vmax,
                color_norm,
                *linewidth,
                *alpha,
                mapper,
            )?;
        }
        SeriesSpec::Quiver {
            x,
            y,
            u,
            v,
            color,
            scale,
            linewidth,
            head_length,
            head_width,
            alpha,
            ..
        } => {
            tessellate_quiver(
                &mut sb.b2,
                x,
                y,
                u,
                v,
                *color,
                *scale,
                *linewidth,
                *head_length,
                *head_width,
                *alpha,
                mapper,
            );
        }
        SeriesSpec::HexBin {
            x,
            y,
            gridsize,
            colormap,
            vmin,
            vmax,
            norm,
            alpha,
            ..
        } => {
            tessellate_v2::tessellate_hexbin(
                &mut sb.b2,
                x,
                y,
                *gridsize,
                colormap,
                *vmin,
                *vmax,
                norm,
                *alpha,
                mapper,
            )?;
        }
        SeriesSpec::Stem {
            x,
            y,
            baseline,
            line_color,
            marker_color,
            linewidth,
            markersize,
            alpha,
            ..
        } => {
            tessellate_v2::tessellate_stem(
                sb,
                x,
                y,
                *baseline,
                *line_color,
                *marker_color,
                *linewidth,
                *markersize,
                *alpha,
                mapper,
            );
        }
        SeriesSpec::Pie {
            values,
            labels,
            colors,
            explode,
            start_angle_deg,
            show_pct,
            alpha,
            ..
        } => {
            tessellate_v2::tessellate_pie(
                sb,
                values,
                labels,
                colors,
                explode,
                *start_angle_deg,
                *show_pct,
                *alpha,
                mapper,
            );
        }
        SeriesSpec::StreamPlot {
            x,
            y,
            u,
            v,
            nrows,
            ncols,
            density,
            color,
            colormap,
            linewidth,
            arrow_size,
            alpha,
            ..
        } => {
            tessellate_v2::tessellate_streamplot(
                &mut sb.b2,
                x,
                y,
                u,
                v,
                *nrows,
                *ncols,
                *density,
                *color,
                colormap.as_deref(),
                *linewidth,
                *arrow_size,
                *alpha,
                color_norm,
                mapper,
                theme,
            )?;
        }
        SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => {}
    }
    Ok(())
}

/// Exact screen-space min/max line decimation for monotonic-x finite data.
///
/// Buckets points into integer pixel columns (`0..plot_width_px`) and emits at most
/// `[first, min_y, max_y, last]` per non-empty column, preserving every peak/trough.
pub(crate) fn decimate_line_minmax(
    x: &[f64],
    y: &[f64],
    mapper: &DataMapper2D<'_>,
    dpi: f64,
) -> Option<Vec<(f64, f64)>> {
    let n = x.len().min(y.len());
    let pb = mapper.plot_box;
    if n < 2 || !pb.width.is_finite() || pb.width <= 0.0 || !dpi.is_finite() || dpi <= 0.0 {
        return None;
    }
    let plot_width_px = pt_to_px(pb.width, dpi).ceil().max(1.0) as usize;
    if n <= 2 * plot_width_px {
        return None;
    }

    let mut non_dec = true;
    let mut non_inc = true;
    let mut prev_x = x[0];
    if !prev_x.is_finite() || !y[0].is_finite() {
        return None;
    }
    for i in 1..n {
        let xi = x[i];
        let yi = y[i];
        if !xi.is_finite() || !yi.is_finite() {
            return None;
        }
        if xi < prev_x {
            non_dec = false;
        }
        if xi > prev_x {
            non_inc = false;
        }
        if !non_dec && !non_inc {
            return None;
        }
        prev_x = xi;
    }

    #[derive(Clone, Copy)]
    struct Bucket {
        first: (f64, f64),
        min_y: (f64, f64),
        max_y: (f64, f64),
        last: (f64, f64),
        min_idx: usize,
        max_idx: usize,
        count: u32,
    }

    let mut buckets = vec![
        Bucket {
            first: (0.0, 0.0),
            min_y: (0.0, 0.0),
            max_y: (0.0, 0.0),
            last: (0.0, 0.0),
            min_idx: 0,
            max_idx: 0,
            count: 0,
        };
        plot_width_px
    ];

    let px_ascending = (non_dec && !mapper.invert_x) || (non_inc && mapper.invert_x && !non_dec);
    let mut left_anchor: Option<(f64, f64)> = None;
    let mut right_anchor: Option<(f64, f64)> = None;

    for i in 0..n {
        let Some((px, py)) = mapper.map_point(x[i], y[i]) else {
            return None;
        };
        if px < pb.x {
            if px_ascending || left_anchor.is_none() {
                left_anchor = Some((px, py));
            }
        } else if px >= pb.x + pb.width {
            if !px_ascending || right_anchor.is_none() {
                right_anchor = Some((px, py));
            }
        } else {
            let col = (((px - pb.x) / pb.width) * plot_width_px as f64)
                .floor()
                .clamp(0.0, (plot_width_px - 1) as f64) as usize;
            let b = &mut buckets[col];
            if b.count == 0 {
                b.first = (px, py);
                b.min_y = (px, py);
                b.max_y = (px, py);
                b.last = (px, py);
                b.min_idx = i;
                b.max_idx = i;
                b.count = 1;
            } else {
                if py < b.min_y.1 {
                    b.min_y = (px, py);
                    b.min_idx = i;
                }
                if py > b.max_y.1 {
                    b.max_y = (px, py);
                    b.max_idx = i;
                }
                b.last = (px, py);
                b.count += 1;
            }
        }
    }

    let mut out = Vec::with_capacity(plot_width_px * 4 + 2);
    let push_dedup = |out: &mut Vec<(f64, f64)>, pt: (f64, f64)| {
        if out
            .last()
            .is_none_or(|&prev| (prev.0 - pt.0).abs() > 1e-9 || (prev.1 - pt.1).abs() > 1e-9)
        {
            out.push(pt);
        }
    };
    let emit_bucket = |out: &mut Vec<(f64, f64)>, b: &Bucket| {
        if b.count == 0 {
            return;
        }
        push_dedup(out, b.first);
        if b.count >= 3 {
            if b.min_idx <= b.max_idx {
                push_dedup(out, b.min_y);
                push_dedup(out, b.max_y);
            } else {
                push_dedup(out, b.max_y);
                push_dedup(out, b.min_y);
            }
        }
        if b.count >= 2 {
            push_dedup(out, b.last);
        }
    };

    if px_ascending {
        if let Some(la) = left_anchor {
            push_dedup(&mut out, la);
        }
        for b in &buckets {
            emit_bucket(&mut out, b);
        }
        if let Some(ra) = right_anchor {
            push_dedup(&mut out, ra);
        }
    } else {
        if let Some(ra) = right_anchor {
            push_dedup(&mut out, ra);
        }
        for b in buckets.iter().rev() {
            emit_bucket(&mut out, b);
        }
        if let Some(la) = left_anchor {
            push_dedup(&mut out, la);
        }
    }

    Some(out)
}

#[allow(clippy::too_many_arguments)]
fn tessellate_line(
    sb: &mut SceneBuilder<'_>,
    x: &[f64],
    y: &[f64],
    color: Color,
    linewidth: f64,
    linestyle: LineStyle,
    marker: MarkerShape,
    markersize: f64,
    alpha: f32,
    step: StepMode,
    mapper: &DataMapper2D<'_>,
) {
    let n = x.len().min(y.len());
    if n == 0 {
        return;
    }
    let line_col = color_to_arr(color, alpha);

    if linestyle != LineStyle::None && linewidth > 0.0 && line_col[3] > 0.0 {
        if sb.options.decimate_lines
            && step == StepMode::None
            && let Some(decimated) = decimate_line_minmax(x, y, mapper, sb.options.dpi)
        {
            if decimated.len() >= 2 {
                sb.b2
                    .push_polyline(&decimated, linewidth, linestyle, line_col);
            }
        } else {
            let mut run: Vec<(f64, f64)> = Vec::new();
            for i in 0..n {
                if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                    if let Some(&(ax, ay)) = run.last() {
                        match step {
                            StepMode::None => run.push((px, py)),
                            StepMode::Pre => {
                                run.push((ax, py));
                                run.push((px, py));
                            }
                            StepMode::Post => {
                                run.push((px, ay));
                                run.push((px, py));
                            }
                            StepMode::Mid => {
                                let mx = 0.5 * (ax + px);
                                run.push((mx, ay));
                                run.push((mx, py));
                                run.push((px, py));
                            }
                        }
                    } else {
                        run.push((px, py));
                    }
                } else if !run.is_empty() {
                    sb.b2.push_polyline(&run, linewidth, linestyle, line_col);
                    run.clear();
                }
            }
            if !run.is_empty() {
                sb.b2.push_polyline(&run, linewidth, linestyle, line_col);
            }
        }
    }

    if marker != MarkerShape::None && markersize > 0.0 {
        if sb.options.instanced_markers
            && let Some(shape_id) = marker_shape_id(marker)
        {
            let inst_start = sb.marker_instances.len() as u32;
            let fill = color_to_arr(color, alpha);
            let rad = (0.5 * markersize) as f32;
            for i in 0..n {
                if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                    sb.marker_instances.push(MarkerInstance {
                        cx: px as f32,
                        cy: py as f32,
                        radius: rad,
                        shape_id,
                        fill_color: fill,
                        edge_color: [0.0; 4],
                        edge_width: 0.0,
                    });
                }
            }
            let inst_end = sb.marker_instances.len() as u32;
            sb.push_marker_instances(Some(mapper.plot_box), inst_start, inst_end);
        } else {
            for i in 0..n {
                if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                    sb.b2
                        .push_marker(marker, px, py, markersize, color, None, 0.0, alpha);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_scatter(
    sb: &mut SceneBuilder<'_>,
    x: &[f64],
    y: &[f64],
    sizes: &[f64],
    color: Color,
    c_values: Option<&[f64]>,
    colormap: Option<&str>,
    vmin: Option<f64>,
    vmax: Option<f64>,
    color_norm: &ColorNorm,
    marker: MarkerShape,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    if marker == MarkerShape::None {
        return Ok(());
    }
    let n = x.len().min(y.len());
    if n == 0 {
        return Ok(());
    }
    let theme = sb.theme;
    let cmap_ctx = if let Some(cv) = c_values {
        let cmap = Colormap::by_name(colormap.unwrap_or(&theme.cmap_sequential))?;
        let (lo, hi) = resolve_vmin_vmax(cv, vmin, vmax);
        Some((cv, cmap, lo, hi))
    } else {
        None
    };

    let default_area = theme.marker_size * theme.marker_size;

    if sb.options.instanced_markers
        && let Some(shape_id) = marker_shape_id(marker)
    {
        let inst_start = sb.marker_instances.len() as u32;
        let ec_arr = edgecolor
            .filter(|_| edgewidth.is_finite() && edgewidth > 0.0)
            .map(|ec| color_to_arr(ec, alpha))
            .unwrap_or([0.0; 4]);
        let ew = if ec_arr[3] > 0.0 {
            edgewidth as f32
        } else {
            0.0
        };
        for i in 0..n {
            let Some((px, py)) = mapper.map_point(x[i], y[i]) else {
                continue;
            };
            let area = if sizes.is_empty() {
                default_area
            } else if sizes.len() == 1 {
                sizes[0]
            } else {
                sizes.get(i).copied().unwrap_or(default_area)
            };
            if !area.is_finite() || area <= 0.0 {
                continue;
            }
            let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
                let v = cv.get(i).copied().unwrap_or(f64::NAN);
                if !v.is_finite() {
                    continue;
                }
                cmap.sample(color_norm.normalize(v, lo, hi))
            } else {
                color
            };
            let fill = color_to_arr(pt_col, alpha);
            if fill[3] <= 0.0 && ec_arr[3] <= 0.0 {
                continue;
            }
            sb.marker_instances.push(MarkerInstance {
                cx: px as f32,
                cy: py as f32,
                radius: (0.5 * area.sqrt()) as f32,
                shape_id,
                fill_color: fill,
                edge_color: ec_arr,
                edge_width: ew,
            });
        }
        let inst_end = sb.marker_instances.len() as u32;
        sb.push_marker_instances(Some(mapper.plot_box), inst_start, inst_end);
        return Ok(());
    }

    for i in 0..n {
        let Some((px, py)) = mapper.map_point(x[i], y[i]) else {
            continue;
        };
        let area = if sizes.is_empty() {
            default_area
        } else if sizes.len() == 1 {
            sizes[0]
        } else {
            sizes.get(i).copied().unwrap_or(default_area)
        };
        if !area.is_finite() || area <= 0.0 {
            continue;
        }
        let diam = area.sqrt();
        let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
            let v = cv.get(i).copied().unwrap_or(f64::NAN);
            if !v.is_finite() {
                continue;
            }
            cmap.sample(color_norm.normalize(v, lo, hi))
        } else {
            color
        };
        sb.b2
            .push_marker(marker, px, py, diam, pt_col, edgecolor, edgewidth, alpha);
    }
    Ok(())
}

fn map_val_with_log_base_fallback(v: f64, mapper: &DataMapper2D<'_>, is_x: bool) -> f64 {
    let mapped = if is_x {
        mapper.map_x(v)
    } else {
        mapper.map_y(v)
    };
    if mapped.is_finite() {
        return mapped;
    }
    if v == 0.0 {
        if is_x {
            if mapper.invert_x {
                mapper.plot_box.right()
            } else {
                mapper.plot_box.x
            }
        } else if mapper.invert_y {
            mapper.plot_box.y
        } else {
            mapper.plot_box.bottom()
        }
    } else {
        f64::NAN
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_bar(
    b2: &mut MeshBuilder2D,
    positions: &[f64],
    heights: &[f64],
    bottoms: Option<&[f64]>,
    width: f64,
    horizontal: bool,
    color: Color,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) {
    let n = positions.len().min(heights.len());
    if n == 0 || !width.is_finite() || width == 0.0 {
        return;
    }
    let half_w = 0.5 * width.abs();
    let fill_col = color_to_arr(color, alpha);
    let edge_col = edgecolor.map(|ec| color_to_arr(ec, alpha));

    for i in 0..n {
        let pos = positions[i];
        let h = heights[i];
        let b = bottoms.and_then(|bs| bs.get(i).copied()).unwrap_or(0.0);
        if !pos.is_finite() || !h.is_finite() || !b.is_finite() {
            continue;
        }
        let (cx0, cy0, cx1, cy1) = if !horizontal {
            (
                mapper.map_x(pos - half_w),
                map_val_with_log_base_fallback(b, mapper, false),
                mapper.map_x(pos + half_w),
                mapper.map_y(b + h),
            )
        } else {
            (
                map_val_with_log_base_fallback(b, mapper, true),
                mapper.map_y(pos - half_w),
                mapper.map_x(b + h),
                mapper.map_y(pos + half_w),
            )
        };
        if !cx0.is_finite() || !cy0.is_finite() || !cx1.is_finite() || !cy1.is_finite() {
            continue;
        }
        let rx = cx0.min(cx1);
        let ry = cy0.min(cy1);
        let rw = (cx1 - cx0).abs();
        let rh = (cy1 - cy0).abs();
        b2.push_rect(rx, ry, rw, rh, fill_col);
        if let Some(ec) = edge_col {
            b2.push_rect_outline(rx, ry, rw, rh, edgewidth, ec);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_histogram(
    b2: &mut MeshBuilder2D,
    values: &[f64],
    bins: usize,
    range: Option<(f64, f64)>,
    density: bool,
    cumulative: bool,
    horizontal: bool,
    color: Color,
    edgecolor: Option<Color>,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    let hist = compute_histogram(values, bins, range, density, cumulative);
    if hist.counts.is_empty() || hist.edges.len() != hist.counts.len() + 1 {
        return;
    }
    let fill_col = color_to_arr(color, alpha);
    let edge_col = edgecolor.map(|ec| color_to_arr(ec, alpha));
    let edgewidth = theme.patch_linewidth;

    for (i, &c) in hist.counts.iter().enumerate() {
        let e0 = hist.edges[i];
        let e1 = hist.edges[i + 1];
        if !e0.is_finite() || !e1.is_finite() || !c.is_finite() {
            continue;
        }
        let (cx0, cy0, cx1, cy1) = if !horizontal {
            (
                mapper.map_x(e0),
                map_val_with_log_base_fallback(0.0, mapper, false),
                mapper.map_x(e1),
                mapper.map_y(c),
            )
        } else {
            (
                map_val_with_log_base_fallback(0.0, mapper, true),
                mapper.map_y(e0),
                mapper.map_x(c),
                mapper.map_y(e1),
            )
        };
        if !cx0.is_finite() || !cy0.is_finite() || !cx1.is_finite() || !cy1.is_finite() {
            continue;
        }
        let rx = cx0.min(cx1);
        let ry = cy0.min(cy1);
        let rw = (cx1 - cx0).abs();
        let rh = (cy1 - cy0).abs();
        b2.push_rect(rx, ry, rw, rh, fill_col);
        if let Some(ec) = edge_col {
            b2.push_rect_outline(rx, ry, rw, rh, edgewidth, ec);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_boxplot(
    b2: &mut MeshBuilder2D,
    groups: &[BoxGroupData],
    positions: &[f64],
    width: f64,
    horizontal: bool,
    show_fliers: bool,
    show_means: bool,
    color: Color,
    edgecolor: Color,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    if groups.is_empty() || !width.is_finite() || width == 0.0 {
        return;
    }
    let hw = 0.5 * width.abs();
    let cw = 0.25 * width.abs();
    let stroke_w = theme.patch_linewidth.max(0.8);
    let median_w = (stroke_w * 1.8).max(1.3);
    let fill_col = color_to_arr(color, alpha);
    let edge_col = color_to_arr(edgecolor, alpha);

    for (i, group) in groups.iter().enumerate() {
        if !group.values.iter().any(|v| v.is_finite()) {
            continue;
        }
        let pos = positions.get(i).copied().unwrap_or(i as f64);
        if !pos.is_finite() {
            continue;
        }
        let stats = compute_box_stats(&group.values);
        let map_pv = |p: f64, v: f64| -> Option<(f64, f64)> {
            if horizontal {
                mapper.map_point(v, p)
            } else {
                mapper.map_point(p, v)
            }
        };

        if let (Some((x0, y0)), Some((x1, y1))) = (map_pv(pos, stats.min_whisker), map_pv(pos, stats.q1)) {
            b2.push_line_segment(x0, y0, x1, y1, stroke_w, edge_col);
        }
        if let (Some((x0, y0)), Some((x1, y1))) = (map_pv(pos, stats.q3), map_pv(pos, stats.max_whisker)) {
            b2.push_line_segment(x0, y0, x1, y1, stroke_w, edge_col);
        }
        for &wval in &[stats.min_whisker, stats.max_whisker] {
            if let (Some((x0, y0)), Some((x1, y1))) = (map_pv(pos - cw, wval), map_pv(pos + cw, wval)) {
                b2.push_line_segment(x0, y0, x1, y1, stroke_w, edge_col);
            }
        }
        if let (Some((x0, y0)), Some((x1, y1))) = (map_pv(pos - hw, stats.q1), map_pv(pos + hw, stats.q3)) {
            let rx = x0.min(x1);
            let ry = y0.min(y1);
            let rw = (x1 - x0).abs();
            let rh = (y1 - y0).abs();
            b2.push_rect(rx, ry, rw, rh, fill_col);
            b2.push_rect_outline(rx, ry, rw, rh, stroke_w, edge_col);
        }
        if let (Some((x0, y0)), Some((x1, y1))) = (map_pv(pos - hw, stats.median), map_pv(pos + hw, stats.median)) {
            b2.push_line_segment(x0, y0, x1, y1, median_w, edge_col);
        }
        if show_means && let Some((mx, my)) = map_pv(pos, stats.mean) {
            b2.push_marker(
                MarkerShape::Diamond,
                mx,
                my,
                (theme.marker_size * 1.15).max(4.5),
                Color::WHITE,
                Some(edgecolor),
                stroke_w,
                alpha,
            );
        }
        if show_fliers {
            for &flier in &stats.fliers {
                if let Some((fx, fy)) = map_pv(pos, flier) {
                    b2.push_marker(
                        MarkerShape::Circle,
                        fx,
                        fy,
                        3.5,
                        Color::TRANSPARENT,
                        Some(edgecolor),
                        stroke_w,
                        alpha,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_violinplot(
    b2: &mut MeshBuilder2D,
    groups: &[ViolinGroupData],
    positions: &[f64],
    width: f64,
    horizontal: bool,
    show_box: bool,
    show_median: bool,
    color: Color,
    edgecolor: Color,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    if groups.is_empty() || !width.is_finite() || width == 0.0 {
        return;
    }
    let hw = 0.5 * width.abs();
    let stroke_w = theme.patch_linewidth.max(0.8);
    let fill_col = color_to_arr(color, alpha);
    let edge_col = color_to_arr(edgecolor, alpha);

    for (i, group) in groups.iter().enumerate() {
        if !group.values.iter().any(|v| v.is_finite()) {
            continue;
        }
        let pos = positions.get(i).copied().unwrap_or(i as f64);
        if !pos.is_finite() {
            continue;
        }
        let stats = compute_violin_stats(&group.values, 64);
        if stats.grid.is_empty() || stats.grid.len() != stats.density.len() {
            continue;
        }
        let max_d = stats.density.iter().copied().fold(0.0_f64, f64::max);
        if max_d <= 0.0 || !max_d.is_finite() {
            continue;
        }

        let map_pv = |p: f64, v: f64| -> Option<(f64, f64)> {
            if horizontal {
                mapper.map_point(v, p)
            } else {
                mapper.map_point(p, v)
            }
        };

        let mut left_pts = Vec::with_capacity(stats.grid.len());
        let mut right_pts = Vec::with_capacity(stats.grid.len());
        for (&g, &d) in stats.grid.iter().zip(stats.density.iter()) {
            let off = (d / max_d) * hw;
            if let (Some(lp), Some(rp)) = (map_pv(pos - off, g), map_pv(pos + off, g)) {
                left_pts.push(lp);
                right_pts.push(rp);
            }
        }
        if left_pts.len() >= 2 {
            for k in 0..(left_pts.len() - 1) {
                b2.push_quad(left_pts[k], right_pts[k], right_pts[k + 1], left_pts[k + 1], fill_col);
            }
            if edge_col[3] > 0.0 && stroke_w > 0.0 {
                let mut outline = Vec::with_capacity(left_pts.len() * 2 + 1);
                outline.extend_from_slice(&right_pts);
                outline.extend(left_pts.iter().rev().copied());
                outline.push(right_pts[0]);
                b2.push_solid_polyline(&outline, stroke_w, edge_col);
            }
        }

        let bs = &stats.box_stats;
        if show_box {
            if let (Some((x0, y0)), Some((x1, y1))) = (map_pv(pos, bs.min_whisker), map_pv(pos, bs.max_whisker)) {
                b2.push_line_segment(x0, y0, x1, y1, stroke_w, edge_col);
            }
            let inner_hw = hw * 0.14;
            if let (Some((x0, y0)), Some((x1, y1))) = (map_pv(pos - inner_hw, bs.q1), map_pv(pos + inner_hw, bs.q3)) {
                let (rx, ry, mut rw, mut rh) = (x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs());
                let min_bar_px = 2.6;
                let (adj_rx, adj_ry) = if !horizontal && rw < min_bar_px {
                    let cx = rx + 0.5 * rw;
                    rw = min_bar_px;
                    (cx - 0.5 * rw, ry)
                } else if horizontal && rh < min_bar_px {
                    let cy = ry + 0.5 * rh;
                    rh = min_bar_px;
                    (rx, cy - 0.5 * rh)
                } else {
                    (rx, ry)
                };
                b2.push_rect(adj_rx, adj_ry, rw, rh, edge_col);
            }
        }
        if show_median && let Some((mx, my)) = map_pv(pos, bs.median) {
            b2.push_marker(
                MarkerShape::Circle,
                mx,
                my,
                3.6,
                Color::WHITE,
                Some(edgecolor),
                stroke_w,
                alpha,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_fill_between(
    b2: &mut MeshBuilder2D,
    x: &[f64],
    y1: &[f64],
    y2: &[f64],
    color: Color,
    alpha: f32,
    edgecolor: Option<Color>,
    edgewidth: f64,
    mapper: &DataMapper2D<'_>,
) {
    let n = x.len().min(y1.len()).min(y2.len());
    if n < 2 {
        return;
    }
    let fill_col = color_to_arr(color, alpha);
    let edge_col = edgecolor.map(|ec| color_to_arr(ec, alpha));

    let mut top_run: Vec<(f64, f64)> = Vec::new();
    let mut bot_run: Vec<(f64, f64)> = Vec::new();

    let flush = |b2: &mut MeshBuilder2D, top: &mut Vec<(f64, f64)>, bot: &mut Vec<(f64, f64)>| {
        if top.len() >= 2 {
            if fill_col[3] > 0.0 {
                for i in 0..(top.len() - 1) {
                    b2.push_quad(top[i], top[i + 1], bot[i + 1], bot[i], fill_col);
                }
            }
            if let Some(ec) = edge_col
                && edgewidth > 0.0
                && ec[3] > 0.0
            {
                b2.push_solid_polyline(top, edgewidth, ec);
                b2.push_solid_polyline(bot, edgewidth, ec);
            }
        }
        top.clear();
        bot.clear();
    };

    for i in 0..n {
        if let (Some(p1), Some(p2)) = (mapper.map_point(x[i], y1[i]), mapper.map_point(x[i], y2[i])) {
            top_run.push(p1);
            bot_run.push(p2);
        } else {
            flush(b2, &mut top_run, &mut bot_run);
        }
    }
    flush(b2, &mut top_run, &mut bot_run);
}

#[allow(clippy::too_many_arguments)]
fn tessellate_errorbar(
    b2: &mut MeshBuilder2D,
    x: &[f64],
    y: &[f64],
    xerr: Option<&[f64]>,
    yerr: Option<&[f64]>,
    color: Color,
    linewidth: f64,
    capsize: f64,
    marker: MarkerShape,
    markersize: f64,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) {
    let n = x.len().min(y.len());
    if n == 0 {
        return;
    }
    let col = color_to_arr(color, alpha);
    let lw = linewidth.max(0.8);

    if linewidth > 0.0 && col[3] > 0.0 {
        let mut run: Vec<(f64, f64)> = Vec::new();
        for i in 0..n {
            if let Some(p) = mapper.map_point(x[i], y[i]) {
                run.push(p);
            } else if run.len() >= 2 {
                b2.push_solid_polyline(&run, linewidth, col);
                run.clear();
            } else {
                run.clear();
            }
        }
        if run.len() >= 2 {
            b2.push_solid_polyline(&run, linewidth, col);
        }
    }

    for i in 0..n {
        let Some((px, py)) = mapper.map_point(x[i], y[i]) else {
            continue;
        };
        if let Some(xe) = xerr
            && let Some(&err) = xe.get(i)
            && err.is_finite()
            && err >= 0.0
            && let (Some((x_lo, _)), Some((x_hi, _))) = (
                mapper.map_point(x[i] - err, y[i]),
                mapper.map_point(x[i] + err, y[i]),
            )
        {
            b2.push_line_segment(x_lo, py, x_hi, py, lw, col);
            if capsize > 0.0 {
                b2.push_line_segment(x_lo, py - capsize, x_lo, py + capsize, lw, col);
                b2.push_line_segment(x_hi, py - capsize, x_hi, py + capsize, lw, col);
            }
        }
        if let Some(ye) = yerr
            && let Some(&err) = ye.get(i)
            && err.is_finite()
            && err >= 0.0
            && let (Some((_, y_lo)), Some((_, y_hi))) = (
                mapper.map_point(x[i], y[i] - err),
                mapper.map_point(x[i], y[i] + err),
            )
        {
            b2.push_line_segment(px, y_lo, px, y_hi, lw, col);
            if capsize > 0.0 {
                b2.push_line_segment(px - capsize, y_lo, px + capsize, y_lo, lw, col);
                b2.push_line_segment(px - capsize, y_hi, px + capsize, y_hi, lw, col);
            }
        }
    }

    if marker != MarkerShape::None && markersize > 0.0 {
        for i in 0..n {
            if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                b2.push_marker(marker, px, py, markersize, color, None, 0.0, alpha);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_image(
    b2: &mut MeshBuilder2D,
    data: &[f64],
    nrows: usize,
    ncols: usize,
    extent: Option<[f64; 4]>,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    color_norm: &ColorNorm,
    origin_lower: bool,
    interpolation: Interpolation,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    if nrows == 0 || ncols == 0 || nrows.checked_mul(ncols) != Some(data.len()) {
        return Ok(());
    }
    let cmap = Colormap::by_name(colormap)?;
    let (lo, hi) = resolve_vmin_vmax(data, vmin, vmax);
    let [xmin, xmax, ymin, ymax] =
        extent.unwrap_or([-0.5, ncols as f64 - 0.5, -0.5, nrows as f64 - 0.5]);

    let Some((cx0, cy0)) = mapper.map_point(xmin, ymin) else {
        return Ok(());
    };
    let Some((cx1, cy1)) = mapper.map_point(xmax, ymax) else {
        return Ok(());
    };
    let rx = cx0.min(cx1);
    let ry = cy0.min(cy1);
    let rw = (cx1 - cx0).abs();
    let rh = (cy1 - cy0).abs();
    if rw <= 0.0 || rh <= 0.0 {
        return Ok(());
    }

    let flip_x = cx0 > cx1;
    let flip_y = origin_lower ^ (cy0 < cy1);
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }

    let sample_cell = |py_r: usize, px_c: usize| -> Option<[f32; 4]> {
        let src_r = if flip_y { nrows - 1 - py_r } else { py_r };
        let src_c = if flip_x { ncols - 1 - px_c } else { px_c };
        let val = data[src_r * ncols + src_c];
        if !val.is_finite() {
            return None;
        }
        let col = cmap.sample(color_norm.normalize(val, lo, hi));
        Some(color_to_arr(col, eff_alpha))
    };

    match interpolation {
        Interpolation::Nearest => {
            let cw = rw / ncols as f64;
            let ch = rh / nrows as f64;
            for r in 0..nrows {
                let y = ry + r as f64 * ch;
                for c in 0..ncols {
                    if let Some(col) = sample_cell(r, c) {
                        b2.push_rect(rx + c as f64 * cw, y, cw, ch, col);
                    }
                }
            }
        }
        Interpolation::Bilinear => {
            let corner_color = |gr: usize, gc: usize| -> [f32; 4] {
                let r_lo = gr.saturating_sub(1);
                let r_hi = gr.min(nrows - 1);
                let c_lo = gc.saturating_sub(1);
                let c_hi = gc.min(ncols - 1);
                let mut acc = [0.0_f32; 4];
                let mut count = 0.0_f32;
                for rr in [r_lo, r_hi] {
                    for cc in [c_lo, c_hi] {
                        if let Some(col) = sample_cell(rr, cc) {
                            acc[0] += col[0];
                            acc[1] += col[1];
                            acc[2] += col[2];
                            acc[3] += col[3];
                            count += 1.0;
                        }
                    }
                }
                if count > 0.0 {
                    [acc[0] / count, acc[1] / count, acc[2] / count, acc[3] / count]
                } else {
                    [0.0; 4]
                }
            };
            let base = b2.verts.len() as u32;
            let stride = (ncols + 1) as u32;
            for gr in 0..=nrows {
                let y = ry + (gr as f64 / nrows as f64) * rh;
                for gc in 0..=ncols {
                    let x = rx + (gc as f64 / ncols as f64) * rw;
                    let col = corner_color(gr, gc);
                    b2.push_vert(x, y, col);
                }
            }
            for r in 0..nrows as u32 {
                for c in 0..ncols as u32 {
                    let i0 = base + r * stride + c;
                    let i1 = i0 + 1;
                    let i2 = i0 + stride + 1;
                    let i3 = i0 + stride;
                    b2.push_tri(i0, i1, i2);
                    b2.push_tri(i0, i2, i3);
                }
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn tessellate_quadmesh(
    b2: &mut MeshBuilder2D,
    x_edges: &[f64],
    y_edges: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    color_norm: &ColorNorm,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    if nrows == 0
        || ncols == 0
        || x_edges.len() != ncols + 1
        || y_edges.len() != nrows + 1
        || nrows.checked_mul(ncols) != Some(z.len())
    {
        return Ok(());
    }
    let cmap = Colormap::by_name(colormap)?;
    let (lo, hi) = resolve_vmin_vmax(z, vmin, vmax);
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }

    for r in 0..nrows {
        for c in 0..ncols {
            let val = z[r * ncols + c];
            if !val.is_finite() {
                continue;
            }
            let Some((cx0, cy0)) = mapper.map_point(x_edges[c], y_edges[r]) else {
                continue;
            };
            let Some((cx1, cy1)) = mapper.map_point(x_edges[c + 1], y_edges[r + 1]) else {
                continue;
            };
            let rx = cx0.min(cx1);
            let ry = cy0.min(cy1);
            let rw = (cx1 - cx0).abs();
            let rh = (cy1 - cy0).abs();
            let col = cmap.sample(color_norm.normalize(val, lo, hi));
            b2.push_rect(rx, ry, rw, rh, color_to_arr(col, eff_alpha));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn tessellate_contour(
    b2: &mut MeshBuilder2D,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    levels: &[f64],
    filled: bool,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    color_norm: &ColorNorm,
    linewidth: f64,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    if nrows < 2 || ncols < 2 || nrows.checked_mul(ncols) != Some(z.len()) {
        return Ok(());
    }
    let is_1d = x.len() == ncols && y.len() == nrows;
    let is_2d = x.len() == z.len() && y.len() == z.len();
    if !is_1d && !is_2d {
        return Ok(());
    }

    let cmap = Colormap::by_name(colormap)?;
    let (zmin, zmax) = resolve_vmin_vmax(z, None, None);

    let mut resolved_levels: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved_levels.sort_by(|a, b| a.total_cmp(b));
    resolved_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);

    if resolved_levels.is_empty() || (filled && resolved_levels.len() < 2) {
        let n_auto = 8usize;
        let span = if (zmax - zmin).abs() < 1e-15 { 1.0 } else { zmax - zmin };
        resolved_levels = (0..=n_auto)
            .map(|i| zmin + span * (i as f64 / n_auto as f64))
            .collect();
    }

    let default_vmin = resolved_levels.first().copied().unwrap_or(zmin);
    let default_vmax = resolved_levels.last().copied().unwrap_or(zmax);
    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

    if filled {
        let n_bands = resolved_levels.len().saturating_sub(1);
        if n_bands == 0 {
            return Ok(());
        }
        let band_colors: Vec<[f32; 4]> = (0..n_bands)
            .map(|b| {
                let mid = 0.5 * (resolved_levels[b] + resolved_levels[b + 1]);
                color_to_arr(cmap.sample(color_norm.normalize(mid, lo, hi)), alpha)
            })
            .collect();

        let get_pt = |r: usize, c: usize| -> ([f64; 2], f64) {
            let v = z[r * ncols + c];
            if is_1d {
                ([x[c], y[r]], v)
            } else {
                let idx = r * ncols + c;
                ([x[idx], y[idx]], v)
            }
        };

        let mut mapped = Vec::with_capacity(6);
        for r in 0..(nrows - 1) {
            for c in 0..(ncols - 1) {
                let (p0, v0) = get_pt(r, c);
                let (p1, v1) = get_pt(r, c + 1);
                let (p2, v2) = get_pt(r + 1, c + 1);
                let (p3, v3) = get_pt(r + 1, c);
                if !v0.is_finite()
                    || !v1.is_finite()
                    || !v2.is_finite()
                    || !v3.is_finite()
                    || !p0[0].is_finite()
                    || !p0[1].is_finite()
                    || !p1[0].is_finite()
                    || !p1[1].is_finite()
                    || !p2[0].is_finite()
                    || !p2[1].is_finite()
                    || !p3[0].is_finite()
                    || !p3[1].is_finite()
                {
                    continue;
                }
                let tris = [
                    [(p0, v0), (p1, v1), (p2, v2)],
                    [(p0, v0), (p2, v2), (p3, v3)],
                ];
                for tri in &tris {
                    let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                    let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                    for (b, &col) in band_colors.iter().enumerate() {
                        if col[3] <= 0.0 {
                            continue;
                        }
                        let blo = resolved_levels[b];
                        let bhi = resolved_levels[b + 1];
                        if tmax < blo || tmin > bhi {
                            continue;
                        }
                        let poly = clip_tri_to_band(tri, blo, bhi);
                        if poly.len() < 3 {
                            continue;
                        }
                        mapped.clear();
                        let mut ok = true;
                        for &(px, py) in &poly {
                            if let Some(mp) = mapper.map_point(px, py) {
                                mapped.push(mp);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok && mapped.len() >= 3 {
                            b2.push_convex_poly(&mapped, col);
                        }
                    }
                }
            }
        }
    } else {
        let contour_levels = compute_contours(x, y, z, nrows, ncols, &resolved_levels);
        let lw = linewidth.max(0.5);
        let mut run = Vec::new();
        for cl in contour_levels {
            let col = color_to_arr(cmap.sample(color_norm.normalize(cl.level, lo, hi)), alpha);
            if col[3] <= 0.0 {
                continue;
            }
            for poly in &cl.polylines {
                run.clear();
                for &[px, py] in poly {
                    if let Some(mp) = mapper.map_point(px, py) {
                        run.push(mp);
                    } else if run.len() >= 2 {
                        b2.push_solid_polyline(&run, lw, col);
                        run.clear();
                    } else {
                        run.clear();
                    }
                }
                if run.len() >= 2 {
                    b2.push_solid_polyline(&run, lw, col);
                }
            }
        }
    }
    Ok(())
}

fn clip_tri_to_band(tri: &[([f64; 2], f64); 3], blo: f64, bhi: f64) -> Vec<(f64, f64)> {
    let poly = clip_poly_halfplane(tri, blo, true);
    if poly.len() < 3 {
        return Vec::new();
    }
    let poly = clip_poly_halfplane(&poly, bhi, false);
    if poly.len() < 3 {
        return Vec::new();
    }
    poly.into_iter().map(|(p, _)| (p[0], p[1])).collect()
}

fn clip_poly_halfplane(
    poly: &[([f64; 2], f64)],
    thresh: f64,
    keep_ge: bool,
) -> Vec<([f64; 2], f64)> {
    let inside = |v: f64| if keep_ge { v >= thresh } else { v <= thresh };
    let intersect = |a: ([f64; 2], f64), b: ([f64; 2], f64)| -> ([f64; 2], f64) {
        let dv = b.1 - a.1;
        let t = if dv.abs() < 1e-18 {
            0.5
        } else {
            ((thresh - a.1) / dv).clamp(0.0, 1.0)
        };
        (
            [
                a.0[0] + t * (b.0[0] - a.0[0]),
                a.0[1] + t * (b.0[1] - a.0[1]),
            ],
            thresh,
        )
    };

    let mut out = Vec::with_capacity(poly.len() + 2);
    if poly.is_empty() {
        return out;
    }
    let mut prev = poly[poly.len() - 1];
    let mut prev_in = inside(prev.1);
    for &curr in poly {
        let curr_in = inside(curr.1);
        if curr_in {
            if !prev_in {
                out.push(intersect(prev, curr));
            }
            out.push(curr);
        } else if prev_in {
            out.push(intersect(prev, curr));
        }
        prev = curr;
        prev_in = curr_in;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn tessellate_quiver(
    b2: &mut MeshBuilder2D,
    x: &[f64],
    y: &[f64],
    u: &[f64],
    v: &[f64],
    color: Color,
    scale: Option<f64>,
    linewidth: f64,
    head_length: f64,
    head_width: f64,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) {
    let n = x.len().min(y.len()).min(u.len()).min(v.len());
    if n == 0 {
        return;
    }
    let col = color_to_arr(color, alpha);
    if col[3] <= 0.0 {
        return;
    }

    let mut max_mag = 0.0_f64;
    for i in 0..n {
        if u[i].is_finite() && v[i].is_finite() {
            max_mag = max_mag.max(u[i].hypot(v[i]));
        }
    }
    if max_mag <= 0.0 {
        return;
    }

    let target_max_pt =
        (mapper.plot_box.width.min(mapper.plot_box.height) / ((n as f64).sqrt().max(2.0) * 1.4))
            .clamp(10.0, 26.0);
    let sx_dir = if mapper.invert_x { -1.0 } else { 1.0 };
    let sy_dir = if mapper.invert_y { 1.0 } else { -1.0 };
    let lw = if linewidth.is_finite() {
        linewidth.max(0.6)
    } else {
        0.6
    };
    let eff_hl = if head_length.is_finite() {
        head_length.max(1.5)
    } else {
        4.0
    };
    let eff_hw = if head_width.is_finite() {
        head_width.max(1.0)
    } else {
        3.0
    };

    for i in 0..n {
        if !u[i].is_finite() || !v[i].is_finite() {
            continue;
        }
        let Some((px, py)) = mapper.map_point(x[i], y[i]) else {
            continue;
        };
        let (tx, ty) = if let Some(s) = scale.filter(|s| s.is_finite() && *s > 0.0) {
            if let Some((ex, ey)) = mapper.map_point(x[i] + u[i] * s, y[i] + v[i] * s) {
                (ex, ey)
            } else {
                continue;
            }
        } else {
            let factor = target_max_pt / max_mag;
            (px + u[i] * factor * sx_dir, py + v[i] * factor * sy_dir)
        };

        let dx = tx - px;
        let dy = ty - py;
        let len = dx.hypot(dy);
        if len < 1e-3 || !len.is_finite() {
            continue;
        }
        let ux = dx / len;
        let uy = dy / len;
        let perp_x = -uy;
        let perp_y = ux;

        let hl = eff_hl.min(len * 0.65);
        let hw = 0.5 * eff_hw;
        let sx_end = tx - ux * hl;
        let sy_end = ty - uy * hl;

        b2.push_line_segment(px, py, sx_end, sy_end, lw, col);
        let head = [
            (tx, ty),
            (sx_end + perp_x * hw, sy_end + perp_y * hw),
            (sx_end - perp_x * hw, sy_end - perp_y * hw),
        ];
        b2.push_convex_poly(&head, col);
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_axes_3d(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
    cam: &Camera3D,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let theme = sb.theme;
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    sb.begin_2d(Some(pb));
    sb.b2
        .push_rect(pb.x, pb.y, pb.width, pb.height, color_to_arr(bg, 1.0));
    sb.flush_2d();

    let b3 = &mut sb.b3;

    let z_bounds = al.z_bounds.unwrap_or((0.0, 1.0));
    let mapper = Mapper3D {
        cam,
        pb_x: pb.x,
        pb_y: pb.y,
        pb_w: pb.width,
        pb_h: pb.height,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        z_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        zscale: &ax.config.zscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    };

    let eye = cam.eye_position();
    let eye_dir = eye.normalize_or_zero();
    let bx: f32 = if eye.x >= 0.0 { -0.5 } else { 0.5 };
    let by: f32 = if eye.y >= 0.0 { -0.5 } else { 0.5 };
    let bz: f32 = if eye.z >= 0.0 { -0.5 } else { 0.5 };
    let fx: f32 = -bx;
    let fy: f32 = -by;
    let fz: f32 = -bz;

    // 1. Back panes
    let back_solid_start = b3.idx_pos();
    let pane_fill = color_to_arr(bg.lerp(theme.axes_edgecolor, 0.035), 1.0);
    let back_faces = [
        [
            Vec3::new(bx, by, bz),
            Vec3::new(fx, by, bz),
            Vec3::new(fx, fy, bz),
            Vec3::new(bx, fy, bz),
        ],
        [
            Vec3::new(bx, by, bz),
            Vec3::new(fx, by, bz),
            Vec3::new(fx, by, fz),
            Vec3::new(bx, by, fz),
        ],
        [
            Vec3::new(bx, by, bz),
            Vec3::new(bx, fy, bz),
            Vec3::new(bx, fy, fz),
            Vec3::new(bx, by, fz),
        ],
    ];
    for face in back_faces {
        b3.push_quad(face[0], face[1], face[2], face[3], Vec3::ZERO, pane_fill);
    }
    let back_solid_end = b3.idx_pos();

    // 2. Back grid lines & 9 back cube edges
    let back_line_start = b3.idx_pos();
    let grid_col = color_to_arr(theme.grid_color, theme.grid_alpha.max(0.08));
    for t in &al.x_ticks.major {
        if let Some(nx) = mapper.norm_x(t.value)
            && (-0.501..=0.501).contains(&nx)
        {
            b3.push_line(Vec3::new(nx, by, bz), Vec3::new(nx, fy, bz), grid_col);
            b3.push_line(Vec3::new(nx, by, bz), Vec3::new(nx, by, fz), grid_col);
        }
    }
    for t in &al.y_ticks.major {
        if let Some(ny) = mapper.norm_y(t.value)
            && (-0.501..=0.501).contains(&ny)
        {
            b3.push_line(Vec3::new(bx, ny, bz), Vec3::new(fx, ny, bz), grid_col);
            b3.push_line(Vec3::new(bx, ny, bz), Vec3::new(bx, ny, fz), grid_col);
        }
    }
    if let Some(zt) = &al.z_ticks {
        for t in &zt.major {
            if let Some(nz) = mapper.norm_z(t.value)
                && (-0.501..=0.501).contains(&nz)
            {
                b3.push_line(Vec3::new(bx, by, nz), Vec3::new(fx, by, nz), grid_col);
                b3.push_line(Vec3::new(bx, by, nz), Vec3::new(bx, fy, nz), grid_col);
            }
        }
    }

    let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
    let back_edges = [
        (Vec3::new(bx, by, bz), Vec3::new(fx, by, bz)),
        (Vec3::new(bx, by, bz), Vec3::new(bx, fy, bz)),
        (Vec3::new(bx, by, bz), Vec3::new(bx, by, fz)),
        (Vec3::new(fx, by, bz), Vec3::new(fx, fy, bz)),
        (Vec3::new(fx, by, bz), Vec3::new(fx, by, fz)),
        (Vec3::new(bx, fy, bz), Vec3::new(fx, fy, bz)),
        (Vec3::new(bx, fy, bz), Vec3::new(bx, fy, fz)),
        (Vec3::new(bx, by, fz), Vec3::new(fx, by, fz)),
        (Vec3::new(bx, by, fz), Vec3::new(bx, fy, fz)),
    ];
    for (a, b) in back_edges {
        b3.push_line(a, b, edge_col);
    }
    let back_line_end = b3.idx_pos();

    // 3. Hardware Z-buffered 3D solids (`Surface3D`, `Mesh3D`, `Scatter3D`)
    let solid_start = b3.idx_pos();
    for series in &ax.series {
        match series {
            SeriesSpec::Surface3D {
                x,
                y,
                z,
                nrows,
                ncols,
                colormap,
                vmin,
                vmax,
                alpha,
                ..
            } => {
                tessellate_surface_3d(
                    b3,
                    &mapper,
                    x,
                    y,
                    z,
                    *nrows,
                    *ncols,
                    colormap,
                    *vmin,
                    *vmax,
                    *alpha,
                    &ax.config.color_norm,
                )?;
            }
            SeriesSpec::Mesh3D {
                vertices,
                indices,
                vertex_colors,
                face_color,
                alpha,
                ..
            } => {
                tessellate_mesh_3d(
                    b3,
                    &mapper,
                    vertices,
                    indices,
                    vertex_colors.as_deref(),
                    *face_color,
                    *alpha,
                );
            }
            SeriesSpec::Scatter3D {
                x,
                y,
                z,
                sizes,
                color,
                c_values,
                colormap,
                vmin,
                vmax,
                alpha,
                ..
            } => {
                tessellate_scatter_3d(
                    b3,
                    &mapper,
                    x,
                    y,
                    z,
                    sizes,
                    *color,
                    c_values.as_deref(),
                    colormap.as_deref(),
                    *vmin,
                    *vmax,
                    *alpha,
                    &ax.config.color_norm,
                    theme,
                )?;
            }
            _ => {}
        }
    }
    let solid_end = b3.idx_pos();

    // 4. Hardware Z-buffered 3D lines (`Line3D` + `Surface3D` wireframes)
    let line_start = b3.idx_pos();
    for series in &ax.series {
        match series {
            SeriesSpec::Line3D {
                x,
                y,
                z,
                color,
                alpha,
                ..
            } => {
                let col = color_to_arr(*color, *alpha);
                let n = x.len().min(y.len()).min(z.len());
                let mut prev: Option<Vec3> = None;
                for i in 0..n {
                    if let Some(cur) = mapper.to_norm(x[i], y[i], z[i]) {
                        if let Some(p0) = prev {
                            b3.push_line(p0, cur, col);
                        }
                        prev = Some(cur);
                    } else {
                        prev = None;
                    }
                }
            }
            SeriesSpec::Surface3D {
                x,
                y,
                z,
                nrows,
                ncols,
                wireframe: true,
                alpha,
                ..
            } => {
                tessellate_surface_wireframe_3d(b3, &mapper, x, y, z, *nrows, *ncols, *alpha, eye_dir);
            }
            _ => {}
        }
    }
    let line_end = b3.idx_pos();

    // 5. Subtle front bounding cube edges
    let front_line_start = b3.idx_pos();
    let front_col = color_to_arr(theme.axes_edgecolor, 0.35);
    let front_edges = [
        (Vec3::new(fx, fy, fz), Vec3::new(bx, fy, fz)),
        (Vec3::new(fx, fy, fz), Vec3::new(fx, by, fz)),
        (Vec3::new(fx, fy, fz), Vec3::new(fx, fy, bz)),
    ];
    for (a, b) in front_edges {
        b3.push_line(a, b, front_col);
    }
    let front_line_end = b3.idx_pos();

    sb.items.push(SceneItem::Batch3D(DrawBatch3D {
        plot_box: pb,
        camera: cam.clone(),
        back_solid_range: back_solid_start..back_solid_end,
        back_line_range: back_line_start..back_line_end,
        solid_range: solid_start..solid_end,
        line_range: line_start..line_end,
        front_line_range: front_line_start..front_line_end,
    }));

    // 6. Projected 3D tick marks & labels (drawn in 2D after the 3D scene)
    sb.begin_2d(None);
    let b2 = &mut sb.b2;
    let labels = &mut sb.labels;
    let tick_len = theme.tick_major_size;
    let tick_lw = theme.tick_major_width;
    let tick_col = color_to_arr(theme.tick_color, 1.0);

    if al.show_x_ticklabels {
        let p_in = mapper.project_norm(Vec3::new(0.0, by, bz));
        let p_out = mapper.project_norm(Vec3::new(0.0, fy, bz));
        let (ox, oy) = unit_dir_2d(p_in, p_out);
        for t in &al.x_ticks.major {
            if let Some(nx) = mapper.norm_x(t.value)
                && (-0.501..=0.501).contains(&nx)
            {
                let p = mapper.project_norm(Vec3::new(nx, fy, bz));
                b2.push_line_segment(p[0], p[1], p[0] + ox * tick_len, p[1] + oy * tick_len, tick_lw, tick_col);
                let dist = tick_len + theme.tick_major_pad + 3.0;
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: p[0] + ox * dist,
                    y_pt: p[1] + oy * dist,
                    font_size_pt: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: theme.tick_color,
                    align: align_from_dir(ox),
                    rotation_deg: 0.0,
                });
            }
        }
    }

    if al.show_y_ticklabels {
        let p_in = mapper.project_norm(Vec3::new(bx, 0.0, bz));
        let p_out = mapper.project_norm(Vec3::new(fx, 0.0, bz));
        let (ox, oy) = unit_dir_2d(p_in, p_out);
        for t in &al.y_ticks.major {
            if let Some(ny) = mapper.norm_y(t.value)
                && (-0.501..=0.501).contains(&ny)
            {
                let p = mapper.project_norm(Vec3::new(fx, ny, bz));
                b2.push_line_segment(p[0], p[1], p[0] + ox * tick_len, p[1] + oy * tick_len, tick_lw, tick_col);
                let dist = tick_len + theme.tick_major_pad + 3.0;
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: p[0] + ox * dist,
                    y_pt: p[1] + oy * dist,
                    font_size_pt: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: theme.tick_color,
                    align: align_from_dir(ox),
                    rotation_deg: 0.0,
                });
            }
        }
    }

    if let Some(zt) = &al.z_ticks {
        let cand_a = mapper.project_norm(Vec3::new(fx, by, 0.0));
        let cand_b = mapper.project_norm(Vec3::new(bx, fy, 0.0));
        let center = mapper.project_norm(Vec3::ZERO);
        let (zx, zy) = if (cand_a[0] - center[0]).abs() >= (cand_b[0] - center[0]).abs() {
            (fx, by)
        } else {
            (bx, fy)
        };
        let edge_pt = mapper.project_norm(Vec3::new(zx, zy, 0.0));
        let ox = if edge_pt[0] >= center[0] { 1.0 } else { -1.0 };
        let align = if ox > 0.0 { TextAlign::Left } else { TextAlign::Right };
        for t in &zt.major {
            if let Some(nz) = mapper.norm_z(t.value)
                && (-0.501..=0.501).contains(&nz)
            {
                let p = mapper.project_norm(Vec3::new(zx, zy, nz));
                b2.push_line_segment(p[0], p[1], p[0] + ox * tick_len, p[1], tick_lw, tick_col);
                let dist = tick_len + theme.tick_major_pad + 1.0;
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: p[0] + ox * dist,
                    y_pt: p[1],
                    font_size_pt: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: theme.tick_color,
                    align,
                    rotation_deg: 0.0,
                });
            }
        }
        if let Some(zlabel) = ax.config.zlabel.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let p_mid = mapper.project_norm(Vec3::new(zx, zy, 0.0));
            let label_offset = tick_len + theme.tick_major_pad + 26.0;
            labels.push(TextLabel {
                text: zlabel.to_string(),
                x_pt: p_mid[0] + ox * label_offset,
                y_pt: p_mid[1],
                font_size_pt: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: -90.0,
            });
        }
    }
    sb.flush_2d();

    Ok(())
}

fn unit_dir_2d(from: [f64; 3], to: [f64; 3]) -> (f64, f64) {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let len = dx.hypot(dy);
    if len < 1e-6 { (0.0, 1.0) } else { (dx / len, dy / len) }
}

fn align_from_dir(ox: f64) -> TextAlign {
    if ox > 0.25 {
        TextAlign::Left
    } else if ox < -0.25 {
        TextAlign::Right
    } else {
        TextAlign::Center
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_surface_3d(
    b3: &mut MeshBuilder3D,
    mapper: &Mapper3D<'_>,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    alpha: f32,
    color_norm: &ColorNorm,
) -> Result<(), WgpuError> {
    if nrows < 2 || ncols < 2 || nrows.checked_mul(ncols) != Some(z.len()) {
        return Ok(());
    }
    let is_1d = x.len() == ncols && y.len() == nrows;
    let is_2d = x.len() == z.len() && y.len() == z.len();
    if !is_1d && !is_2d {
        return Ok(());
    }
    let cmap = Colormap::by_name(colormap)?;
    let (lo, hi) = resolve_vmin_vmax(z, vmin, vmax);

    let mut positions: Vec<Option<Vec3>> = Vec::with_capacity(nrows * ncols);
    let mut colors: Vec<[f32; 4]> = Vec::with_capacity(nrows * ncols);
    for r in 0..nrows {
        for c in 0..ncols {
            let idx = r * ncols + c;
            let (xv, yv) = if is_1d { (x[c], y[r]) } else { (x[idx], y[idx]) };
            let zv = z[idx];
            positions.push(mapper.to_norm(xv, yv, zv));
            let col = if zv.is_finite() {
                color_to_arr(cmap.sample(color_norm.normalize(zv, lo, hi)), alpha)
            } else {
                [0.0; 4]
            };
            colors.push(col);
        }
    }

    // Smooth per-vertex normals via central differences across the surface grid.
    let mut vert_indices: Vec<Option<u32>> = vec![None; nrows * ncols];
    for r in 0..nrows {
        for c in 0..ncols {
            let idx = r * ncols + c;
            let Some(p) = positions[idx] else {
                continue;
            };
            let pl = if c > 0 { positions[r * ncols + (c - 1)] } else { None }.unwrap_or(p);
            let pr = if c + 1 < ncols { positions[r * ncols + (c + 1)] } else { None }.unwrap_or(p);
            let pd = if r > 0 { positions[(r - 1) * ncols + c] } else { None }.unwrap_or(p);
            let pu = if r + 1 < nrows { positions[(r + 1) * ncols + c] } else { None }.unwrap_or(p);
            let du = pr - pl;
            let dv = pu - pd;
            let normal = du.cross(dv).normalize_or_zero();
            vert_indices[idx] = Some(b3.push_vert(p, normal, colors[idx]));
        }
    }

    for r in 0..(nrows - 1) {
        for c in 0..(ncols - 1) {
            let i00 = vert_indices[r * ncols + c];
            let i01 = vert_indices[r * ncols + (c + 1)];
            let i11 = vert_indices[(r + 1) * ncols + (c + 1)];
            let i10 = vert_indices[(r + 1) * ncols + c];
            if let (Some(a), Some(b), Some(d), Some(e)) = (i00, i01, i11, i10) {
                b3.push_tri_idx(a, b, d);
                b3.push_tri_idx(a, d, e);
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn tessellate_surface_wireframe_3d(
    b3: &mut MeshBuilder3D,
    mapper: &Mapper3D<'_>,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    alpha: f32,
    eye_dir: Vec3,
) {
    if nrows < 2 || ncols < 2 || nrows.checked_mul(ncols) != Some(z.len()) {
        return;
    }
    let is_1d = x.len() == ncols && y.len() == nrows;
    let is_2d = x.len() == z.len() && y.len() == z.len();
    if !is_1d && !is_2d {
        return;
    }
    let wire_col = color_to_arr(Color::from_rgba8(30, 34, 42, 165), alpha);
    let nudge = eye_dir * 0.0012;

    let get_p = |r: usize, c: usize| -> Option<Vec3> {
        let idx = r * ncols + c;
        let (xv, yv) = if is_1d { (x[c], y[r]) } else { (x[idx], y[idx]) };
        mapper.to_norm(xv, yv, z[idx]).map(|p| p + nudge)
    };

    for r in 0..nrows {
        for c in 0..ncols {
            let Some(p) = get_p(r, c) else {
                continue;
            };
            if c + 1 < ncols
                && let Some(pr) = get_p(r, c + 1)
            {
                b3.push_line(p, pr, wire_col);
            }
            if r + 1 < nrows
                && let Some(pd) = get_p(r + 1, c)
            {
                b3.push_line(p, pd, wire_col);
            }
        }
    }
}

pub(crate) fn tessellate_mesh_3d(
    b3: &mut MeshBuilder3D,
    mapper: &Mapper3D<'_>,
    vertices: &[[f64; 3]],
    indices: &[[u32; 3]],
    vertex_colors: Option<&[Color]>,
    face_color: Color,
    alpha: f32,
) {
    for &[i0, i1, i2] in indices {
        let (Some(&v0), Some(&v1), Some(&v2)) = (
            vertices.get(i0 as usize),
            vertices.get(i1 as usize),
            vertices.get(i2 as usize),
        ) else {
            continue;
        };
        let (Some(n0), Some(n1), Some(n2)) = (
            mapper.to_norm(v0[0], v0[1], v0[2]),
            mapper.to_norm(v1[0], v1[1], v1[2]),
            mapper.to_norm(v2[0], v2[1], v2[2]),
        ) else {
            continue;
        };
        let normal = (n1 - n0).cross(n2 - n0).normalize_or_zero();
        let (c0, c1, c2) = if let Some(vc) = vertex_colors
            && let (Some(&a), Some(&b), Some(&c)) = (
                vc.get(i0 as usize),
                vc.get(i1 as usize),
                vc.get(i2 as usize),
            ) {
            (
                color_to_arr(a, alpha),
                color_to_arr(b, alpha),
                color_to_arr(c, alpha),
            )
        } else {
            let fc = color_to_arr(face_color, alpha);
            (fc, fc, fc)
        };
        let va = b3.push_vert(n0, normal, c0);
        let vb = b3.push_vert(n1, normal, c1);
        let vc = b3.push_vert(n2, normal, c2);
        b3.push_tri_idx(va, vb, vc);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_scatter_3d(
    b3: &mut MeshBuilder3D,
    mapper: &Mapper3D<'_>,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    sizes: &[f64],
    color: Color,
    c_values: Option<&[f64]>,
    colormap: Option<&str>,
    vmin: Option<f64>,
    vmax: Option<f64>,
    alpha: f32,
    color_norm: &ColorNorm,
    theme: &Theme,
) -> Result<(), WgpuError> {
    let n = x.len().min(y.len()).min(z.len());
    if n == 0 {
        return Ok(());
    }
    let cmap_ctx = if let Some(cv) = c_values {
        let cmap = Colormap::by_name(colormap.unwrap_or(&theme.cmap_sequential))?;
        let (lo, hi) = resolve_vmin_vmax(cv, vmin, vmax);
        Some((cv, cmap, lo, hi))
    } else {
        None
    };

    let default_area = theme.marker_size * theme.marker_size;
    let pb_scale = mapper.pb_w.min(mapper.pb_h).max(40.0);
    let subdivide = n <= 4000;

    for i in 0..n {
        let Some(center) = mapper.to_norm(x[i], y[i], z[i]) else {
            continue;
        };
        let area = if sizes.is_empty() {
            default_area
        } else if sizes.len() == 1 {
            sizes[0]
        } else {
            sizes.get(i).copied().unwrap_or(default_area)
        };
        if !area.is_finite() || area <= 0.0 {
            continue;
        }
        let pt_radius_norm = ((0.5 * area.sqrt()) / pb_scale * 1.4).clamp(0.004, 0.08) as f32;
        let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
            let v = cv.get(i).copied().unwrap_or(f64::NAN);
            if !v.is_finite() {
                continue;
            }
            cmap.sample(color_norm.normalize(v, lo, hi))
        } else {
            color
        };
        b3.push_icosphere(center, pt_radius_norm, color_to_arr(pt_col, alpha), subdivide);
    }
    Ok(())
}

fn tessellate_colorbar(
    b2: &mut MeshBuilder2D,
    labels: &mut Vec<TextLabel>,
    cb: &ColorbarLayout,
    theme: &Theme,
) -> Result<(), WgpuError> {
    let r = cb.bar_rect;
    if !r.x.is_finite()
        || !r.y.is_finite()
        || !r.width.is_finite()
        || !r.height.is_finite()
        || r.width <= 0.0
        || r.height <= 0.0
    {
        return Ok(());
    }
    let cmap = Colormap::by_name(&cb.colormap)?;
    let stops = 64usize;

    let span = cb.vmax - cb.vmin;
    let valid_span = span.is_finite() && span.abs() >= 1e-30;

    // Gradient strip (matches SVG & PDF parity across Linear, Log, TwoSlope, and Boundary norms)
    if let ColorNorm::Boundary(edges) = &cb.norm
        && edges.len() >= 2
    {
        let clean: Vec<f64> = edges.iter().copied().filter(|v| v.is_finite()).collect();
        if clean.len() >= 2 {
            let n_bins = clean.len() - 1;
            for b in 0..n_bins {
                let t = (b as f64 + 0.5) / n_bins as f64;
                let col = color_to_arr(cmap.sample(t), 1.0);
                let (f0, f1) = if valid_span {
                    let a = ((clean[b] - cb.vmin) / span).clamp(0.0, 1.0);
                    let c = ((clean[b + 1] - cb.vmin) / span).clamp(0.0, 1.0);
                    if a <= c { (a, c) } else { (c, a) }
                } else {
                    (b as f64 / n_bins as f64, (b + 1) as f64 / n_bins as f64)
                };
                if (f1 - f0) <= 1e-9 {
                    continue;
                }
                if cb.horizontal {
                    let x0 = r.x + f0 * r.width;
                    let w = (f1 - f0) * r.width;
                    b2.push_rect(x0, r.y, w, r.height, col);
                } else {
                    let y1 = r.bottom() - f0 * r.height;
                    let y0 = r.bottom() - f1 * r.height;
                    b2.push_rect(r.x, y0, r.width, (y1 - y0).abs(), col);
                }
            }
        }
    } else {
        let mut ts: Vec<f64> = (0..stops)
            .map(|s| s as f64 / (stops - 1) as f64)
            .collect();
        if let ColorNorm::TwoSlope { vcenter } = cb.norm
            && valid_span
            && vcenter.is_finite()
        {
            let tc = ((vcenter - cb.vmin) / span).clamp(0.0, 1.0);
            if tc > 0.0 && tc < 1.0 {
                ts.push(tc);
                ts.sort_by(f64::total_cmp);
                ts.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
            }
        }
        let n_ts = ts.len();
        let base = b2.verts.len() as u32;
        for &t in &ts {
            let sample_t = match cb.norm {
                ColorNorm::TwoSlope { .. } if valid_span => {
                    cb.norm.normalize(cb.vmin + t * span, cb.vmin, cb.vmax)
                }
                _ => t,
            };
            let col = color_to_arr(cmap.sample(sample_t), 1.0);
            if cb.horizontal {
                let x = r.x + t * r.width;
                b2.push_vert(x, r.y, col);
                b2.push_vert(x, r.bottom(), col);
            } else {
                let y = r.bottom() - t * r.height;
                b2.push_vert(r.x, y, col);
                b2.push_vert(r.right(), y, col);
            }
        }
        for s in 0..(n_ts - 1) as u32 {
            let i0 = base + s * 2;
            let i1 = i0 + 1;
            let i2 = i0 + 2;
            let i3 = i0 + 3;
            b2.push_tri(i0, i2, i3);
            b2.push_tri(i0, i3, i1);
        }
    }

    if theme.colorbar_frameon {
        b2.push_rect_outline(
            r.x,
            r.y,
            r.width,
            r.height,
            theme.axes_linewidth,
            color_to_arr(theme.axes_edgecolor, 1.0),
        );
    }

    let tick_len = theme.tick_major_size;
    let tick_w = theme.tick_major_width;
    let tick_pad = theme.tick_major_pad;
    let tick_col = color_to_arr(theme.tick_color, 1.0);

    for t in &cb.ticks.major {
        if !t.value.is_finite() || !valid_span {
            continue;
        }
        let raw_u = (t.value - cb.vmin) / span;
        if !(-1e-6..=1.0 + 1e-6).contains(&raw_u) {
            continue;
        }
        let u = match &cb.norm {
            ColorNorm::Log => cb.norm.normalize(t.value, cb.vmin, cb.vmax),
            _ => raw_u.clamp(0.0, 1.0),
        };
        let (_, th) = estimate_text_size(&t.label, theme.tick_label_size, false);

        match cb.side {
            Side::Right => {
                let ty = r.bottom() - u * r.height;
                b2.push_line_segment(r.right(), ty, r.right() + tick_len, ty, tick_w, tick_col);
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: r.right() + tick_len + tick_pad,
                    y_pt: ty,
                    font_size_pt: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: theme.tick_color,
                    align: TextAlign::Left,
                    rotation_deg: 0.0,
                });
            }
            Side::Left => {
                let ty = r.bottom() - u * r.height;
                b2.push_line_segment(r.x - tick_len, ty, r.x, ty, tick_w, tick_col);
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: r.x - tick_len - tick_pad,
                    y_pt: ty,
                    font_size_pt: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: theme.tick_color,
                    align: TextAlign::Right,
                    rotation_deg: 0.0,
                });
            }
            Side::Bottom => {
                let tx = r.x + u * r.width;
                b2.push_line_segment(tx, r.bottom(), tx, r.bottom() + tick_len, tick_w, tick_col);
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: tx,
                    y_pt: r.bottom() + tick_len + tick_pad + 0.5 * th,
                    font_size_pt: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: theme.tick_color,
                    align: TextAlign::Center,
                    rotation_deg: 0.0,
                });
            }
            Side::Top => {
                let tx = r.x + u * r.width;
                b2.push_line_segment(tx, r.y - tick_len, tx, r.y, tick_w, tick_col);
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: tx,
                    y_pt: r.y - tick_len - tick_pad - 0.5 * th,
                    font_size_pt: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: theme.tick_color,
                    align: TextAlign::Center,
                    rotation_deg: 0.0,
                });
            }
        }
    }

    if let Some(lbl) = &cb.label {
        push_positioned_label(labels, lbl);
    }

    Ok(())
}

fn tessellate_legend(
    b2: &mut MeshBuilder2D,
    labels: &mut Vec<TextLabel>,
    legend: &LegendLayout,
    theme: &Theme,
) {
    if legend.items.is_empty() && legend.title.is_none() {
        return;
    }

    if legend.frameon {
        let r = legend.box_rect;
        b2.push_rect(
            r.x,
            r.y,
            r.width,
            r.height,
            color_to_arr(legend.facecolor, legend.framealpha),
        );
        b2.push_rect_outline(
            r.x,
            r.y,
            r.width,
            r.height,
            theme.axes_linewidth,
            color_to_arr(legend.edgecolor, 1.0),
        );
    }

    if let Some(title) = &legend.title {
        push_positioned_label(labels, title);
    }

    for item in &legend.items {
        let sr = item.swatch_rect;
        let cy = sr.center_y();
        let col = item.entry.color;
        match item.entry.kind {
            LegendSwatchKind::Line {
                linewidth,
                linestyle,
                marker,
            } => {
                if linestyle != LineStyle::None && linewidth > 0.0 && col.a > 0.0 {
                    b2.push_polyline(
                        &[(sr.x, cy), (sr.right(), cy)],
                        linewidth,
                        linestyle,
                        color_to_arr(col, 1.0),
                    );
                }
                if marker != MarkerShape::None {
                    let msize = theme.marker_size.min(sr.height.max(3.5));
                    b2.push_marker(marker, sr.center_x(), cy, msize, col, None, 0.0, 1.0);
                }
            }
            LegendSwatchKind::Marker { marker } => {
                let msize = theme.marker_size.min((sr.height * 0.95).max(3.5));
                b2.push_marker(marker, sr.center_x(), cy, msize, col, None, 0.0, 1.0);
            }
            LegendSwatchKind::Patch => {
                b2.push_rect(sr.x, sr.y, sr.width, sr.height, color_to_arr(col, 1.0));
                b2.push_rect_outline(
                    sr.x,
                    sr.y,
                    sr.width,
                    sr.height,
                    theme.patch_linewidth,
                    color_to_arr(theme.patch_edgecolor, 1.0),
                );
            }
        }

        if !item.entry.label.is_empty() {
            labels.push(TextLabel {
                text: item.entry.label.clone(),
                x_pt: item.label_x,
                y_pt: item.label_y,
                font_size_pt: legend.fontsize,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Left,
                rotation_deg: 0.0,
            });
        }
    }
}
