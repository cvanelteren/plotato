//! Fast 2D & 3D geometry tessellator producing flat vertex/index buffers for `wgpu`.

use std::collections::hash_map::DefaultHasher;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_6, PI, TAU};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use glam::Vec3;
use plotato_core::{
    AxesProjection, AxesSpec, BoxGroupData, Camera3D, ColorNorm, ColorbarExtend, FigureSpec,
    Interpolation, LegendSwatchKind, RenderOptions, ScaleKind, SeriesSpec, Side, StepMode, TickLoc,
    TickResult, TwinKind, ViolinGroupData, compute_box_stats, compute_contours, compute_histogram,
    compute_violin_stats, scale_normalize,
};
use plotato_geo::{
    InputCrs, WcsBeamSpec, WcsGridOverlay, WcsScalebarSpec, WcsSpec, format_angular_length,
    project_lonlat_shifted,
};
use plotato_layout::{
    AxesLayout, ColorbarLayout, LayoutResult, LegendLayout, PositionedText, Rect,
    resolve_spine_coord, resolve_x_tick_label_sides, resolve_x_tick_sides,
    resolve_y_tick_label_sides, resolve_y_tick_sides,
};
use plotato_style::{
    Color, Colormap, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, Theme,
    TickDirection, estimate_text_size, pt_to_px,
};

use crate::WgpuError;
use crate::context::{GpuContext, MarkerInstance, Vertex2D, Vertex3D, marker_shape_id};
use crate::scene::{
    Batch2DKind, DrawBatch2D, DrawBatch3D, DrawBatchImage, DrawBatchMarkers, SceneCache, SceneItem,
};
use crate::tessellate_v2;
use crate::tessellate_v3;
use crate::text::{TextBbox, TextLabel};

#[inline]
pub(crate) fn resolve_cmap(spec: &FigureSpec, name: &str) -> Colormap {
    spec.resolve_colormap(name)
        .unwrap_or_else(|_| Colormap::by_name("Viridis").unwrap())
}

#[inline]
pub(crate) fn color_to_arr(c: Color, extra_alpha: f32) -> [f32; 4] {
    let r = if c.r.is_finite() {
        c.r.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let g = if c.g.is_finite() {
        c.g.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let b = if c.b.is_finite() {
        c.b.clamp(0.0, 1.0)
    } else {
        0.0
    };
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
        if custom_dashes.is_none() && dash_offset.is_none() && capstyle.is_none() {
            self.push_polyline(pts, width, linestyle, col);
            return;
        }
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
            self.push_solid_polyline_capped(pts, width, capstyle, col);
        } else {
            self.push_dashed_polyline_styled(pts, width, &dashes, off, capstyle, col);
        }
    }

    fn push_solid_polyline_capped(
        &mut self,
        pts: &[(f64, f64)],
        width: f64,
        capstyle: Option<plotato_style::LineCap>,
        col: [f32; 4],
    ) {
        let Some(cap) = capstyle else {
            self.push_solid_polyline(pts, width, col);
            return;
        };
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
                let mut emit_cap = |cx: f64, cy: f64| {
                    let mut pts = [(0.0, 0.0); 8];
                    for (k, p) in pts.iter_mut().enumerate() {
                        let a = (k as f64) * std::f64::consts::TAU / 8.0;
                        *p = (cx + hw * a.cos(), cy + hw * a.sin());
                    }
                    self.push_convex_poly(&pts, col);
                };
                emit_cap(clean[0].0, clean[0].1);
                let last = clean[clean.len() - 1];
                emit_cap(last.0, last.1);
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
        Some(Vec3::new(self.norm_x(x)?, self.norm_y(y)?, self.norm_z(z)?))
    }

    #[inline]
    fn project_norm(&self, p: Vec3) -> [f64; 3] {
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

pub(crate) struct SceneBuilder<'a> {
    pub b2: MeshBuilder2D,
    pub b3: MeshBuilder3D,
    pub marker_instances: Vec<MarkerInstance>,
    pub items: Vec<SceneItem>,
    pub labels: Vec<TextLabel>,
    pub tick_label_ranges: Vec<(usize, std::ops::Range<usize>)>,
    pub spec: &'a FigureSpec,
    pub theme: &'a Theme,
    pub options: &'a RenderOptions,
    cur_2d_start: u32,
    cur_2d_scissor: Option<Rect>,
    cur_2d_kind: Batch2DKind,
    active_data_axes: Option<usize>,
}

impl<'a> SceneBuilder<'a> {
    fn new(
        fig_width_pt: f64,
        fig_height_pt: f64,
        spec: &'a FigureSpec,
        theme: &'a Theme,
        options: &'a RenderOptions,
    ) -> Self {
        Self {
            b2: MeshBuilder2D::new(fig_width_pt, fig_height_pt),
            b3: MeshBuilder3D::new(),
            marker_instances: Vec::new(),
            items: Vec::new(),
            labels: Vec::new(),
            tick_label_ranges: Vec::new(),
            spec,
            theme,
            options,
            cur_2d_start: 0,
            cur_2d_scissor: None,
            cur_2d_kind: Batch2DKind::Static,
            active_data_axes: None,
        }
    }

    pub(crate) fn begin_2d(&mut self, scissor: Option<Rect>) {
        let kind = match self.active_data_axes {
            Some(id) => Batch2DKind::Data(id),
            None => Batch2DKind::Static,
        };
        self.begin_2d_kind(scissor, kind);
    }

    pub(crate) fn begin_2d_kind(&mut self, scissor: Option<Rect>, kind: Batch2DKind) {
        if self.cur_2d_scissor != scissor || self.cur_2d_kind != kind {
            self.flush_2d();
            self.cur_2d_scissor = scissor;
            self.cur_2d_kind = kind;
            self.cur_2d_start = self.b2.idx_pos();
        }
    }

    pub(crate) fn set_active_data_axes(&mut self, axes_id: Option<usize>, scissor: Option<Rect>) {
        self.active_data_axes = axes_id;
        let kind = match axes_id {
            Some(id) => Batch2DKind::Data(id),
            None => Batch2DKind::Static,
        };
        self.begin_2d_kind(scissor, kind);
    }

    pub(crate) fn flush_2d(&mut self) {
        let end_idx = self.b2.idx_pos();
        if end_idx > self.cur_2d_start {
            self.items.push(SceneItem::Batch2D(DrawBatch2D {
                scissor: self.cur_2d_scissor,
                kind: self.cur_2d_kind,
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
        let data_axes_id = self.active_data_axes;
        if let Some(SceneItem::BatchMarkers(prev)) = self.items.last_mut()
            && prev.scissor == scissor
            && prev.data_axes_id == data_axes_id
            && prev.instance_range.end == start
        {
            prev.instance_range.end = end;
        } else {
            self.items.push(SceneItem::BatchMarkers(DrawBatchMarkers {
                scissor,
                data_axes_id,
                instance_range: start..end,
            }));
        }
        self.cur_2d_scissor = scissor;
        self.cur_2d_start = self.b2.idx_pos();
    }

    pub(crate) fn push_image(&mut self, mut batch: DrawBatchImage) {
        let scissor = batch.scissor;
        batch.data_axes_id = self.active_data_axes;
        self.flush_2d();
        self.items.push(SceneItem::BatchImage(batch));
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
        spec,
        &layout.theme,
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
        tessellate_colorbar(
            &mut sb.b2,
            &mut sb.labels,
            cb,
            sb.spec,
            sb.theme,
            layout.figure_width_pt,
            layout.figure_height_pt,
        )?;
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
    for ann in &spec.annotations {
        let px = ann.x * layout.figure_width_pt;
        let py = (1.0 - ann.y) * layout.figure_height_pt;
        tessellate_single_annotation(&mut sb, ann, px, py, None);
    }

    Ok(SceneCache {
        fig_width_pt: layout.figure_width_pt,
        fig_height_pt: layout.figure_height_pt,
        clear_color: layout.theme.figure_facecolor,
        font_family: layout.theme.font_families.join(", "),
        default_msaa: options.msaa,
        vertices_2d: sb.b2.verts,
        indices_2d: sb.b2.indices,
        marker_instances: sb.marker_instances,
        vertices_3d: sb.b3.verts,
        indices_3d: sb.b3.indices,
        items: sb.items,
        labels: sb.labels,
        tick_label_ranges: sb.tick_label_ranges,
        text_mode: crate::native_fallback_text_mode(spec.text_mode),
    })
}

fn tessellate_axes_recursive(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
) -> Result<(), WgpuError> {
    match &ax.projection {
        AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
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
            show_borders,
            show_rivers,
            center_lon,
            lonlim,
            latlim,
            boundinglat,
            lon_step,
            lat_step,
            show_labels,
            show_lon_labels,
            show_lat_labels,
            dms,
            show_lakes,
            round_boundary,
            show_minor_graticules,
            coast_color,
            border_color,
            river_color,
            lake_color,
            show_innerborders,
            innerborders_color,
        } => {
            tessellate_v2::tessellate_axes_geo(
                sb,
                ax,
                al,
                &tessellate_v2::GeoRenderParams {
                    projection: *projection,
                    show_coastlines: *show_coastlines,
                    show_graticules: *show_graticules,
                    ocean_color: *ocean_color,
                    land_color: *land_color,
                    show_borders: *show_borders,
                    show_rivers: *show_rivers,
                    center_lon: *center_lon,
                    lonlim: *lonlim,
                    latlim: *latlim,
                    boundinglat: *boundinglat,
                    lon_step: *lon_step,
                    lat_step: *lat_step,
                    show_labels: *show_labels,
                    show_lon_labels: *show_lon_labels,
                    show_lat_labels: *show_lat_labels,
                    dms: *dms,
                    show_lakes: *show_lakes,
                    round_boundary: *round_boundary,
                    show_minor_graticules: *show_minor_graticules,
                    coast_color: *coast_color,
                    border_color: *border_color,
                    river_color: *river_color,
                    lake_color: *lake_color,
                    show_innerborders: *show_innerborders,
                    innerborders_color: *innerborders_color,
                },
            )?;
        }
        AxesProjection::Globe3D {
            camera,
            show_coastlines,
            show_graticules,
            ocean_color,
            land_color,
            show_borders,
            show_rivers,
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
                *show_borders,
                *show_rivers,
            )?;
        }
        AxesProjection::Taylor {
            quadrant,
            std_max,
            ref_std,
            show_rmsd,
            corr_ticks,
            theta_unit,
            corr_label,
        } => {
            tessellate_v3::tessellate_axes_taylor(
                sb,
                ax,
                al,
                *quadrant,
                *std_max,
                *ref_std,
                *show_rmsd,
                corr_ticks,
                theta_unit.as_deref(),
                corr_label.as_deref(),
            )?;
        }
    }

    collect_annotations(sb, ax, al);
    let pb = al.plot_box;
    let is_inside_plot = |t: &PositionedText| -> bool {
        t.x >= pb.x && t.x <= pb.right() && t.y >= pb.y && t.y <= pb.bottom()
    };
    let push_styled_label =
        |sb: &mut SceneBuilder<'_>, t: &PositionedText, border: bool, border_w: f64, bbox: bool| {
            if t.text.is_empty() {
                return;
            }
            let text_bbox = if bbox {
                Some(TextBbox {
                    facecolor: Color::WHITE.with_alpha(0.92),
                    edgecolor: sb.theme.axes_edgecolor.with_alpha(0.85),
                    linewidth_pt: 0.5,
                    pad_x_pt: 3.0,
                    pad_y_pt: 1.8,
                    radius_pt: 1.5,
                })
            } else {
                None
            };
            sb.labels.push(TextLabel {
                text: t.text.clone(),
                x_pt: t.x,
                y_pt: t.y,
                font_size_pt: t.font_size,
                weight: t.weight,
                color: t.color,
                align: t.align,
                rotation_deg: t.rotation_deg,
                border_color: if border { Some(Color::WHITE) } else { None },
                border_width_pt: if border { border_w } else { 0.0 },
                bbox: text_bbox,
                linespacing: None,
                italic: false,
            });
        };
    if let Some(xl) = &al.xlabel {
        push_positioned_label(&mut sb.labels, xl);
    }
    if let Some(yl) = &al.ylabel {
        push_positioned_label(&mut sb.labels, yl);
    }
    // Outer titles and outer abc first
    if let Some(t) = &al.title
        && !is_inside_plot(t)
    {
        push_styled_label(sb, t, al.title_border, 2.0, al.title_bbox);
    }
    for t in &al.extra_titles {
        if !is_inside_plot(t) {
            push_styled_label(sb, t, al.title_border, 2.0, al.title_bbox);
        }
    }
    if let Some(a) = &al.abc_label
        && !a.text.is_empty()
        && !is_inside_plot(a)
    {
        push_styled_label(sb, a, al.abc_border, 2.0, al.abc_bbox);
    }
    // Inner titles and inner abc drawn LAST so they sit cleanly above all series & annotations
    if let Some(t) = &al.title
        && is_inside_plot(t)
    {
        push_styled_label(sb, t, al.title_border || !al.title_bbox, 2.5, al.title_bbox);
    }
    for t in &al.extra_titles {
        if is_inside_plot(t) {
            push_styled_label(sb, t, al.title_border || !al.title_bbox, 2.5, al.title_bbox);
        }
    }
    if let Some(a) = &al.abc_label
        && !a.text.is_empty()
        && is_inside_plot(a)
    {
        push_styled_label(sb, a, true, 2.0, al.abc_bbox);
    }

    for (panel_spec, panel_layout) in ax.panels.iter().zip(al.panels.iter()) {
        tessellate_axes_recursive(sb, &panel_spec.axes, &panel_layout.axes)?;
    }

    for (inset_spec, inset_layout) in ax.insets.iter().zip(al.insets.iter()) {
        if inset_spec.indicate_zoom {
            let ind_col = if inset_spec.indicator_color.a > 0.0 {
                color_to_arr(inset_spec.indicator_color, 1.0)
            } else {
                color_to_arr(sb.theme.axes_edgecolor, 0.75)
            };
            let lw = inset_spec
                .indicator_linewidth
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(0.9);
            let conn_style = if inset_spec.indicator_dashed {
                LineStyle::Dashed
            } else {
                LineStyle::Solid
            };
            sb.begin_2d(Some(al.plot_box));
            if let Some(ind) = inset_layout.indicator_rect {
                if let Some(fc) = inset_spec.indicator_facecolor
                    && fc.a > 0.0
                {
                    sb.b2
                        .push_rect(ind.x, ind.y, ind.width, ind.height, color_to_arr(fc, 1.0));
                }
                sb.b2
                    .push_rect_outline(ind.x, ind.y, ind.width, ind.height, lw, ind_col);
            }
            for &(p0, p1) in &inset_layout.connectors {
                sb.b2
                    .push_polyline(&[(p0[0], p0[1]), (p1[0], p1[1])], lw, conn_style, ind_col);
            }
            sb.flush_2d();
        }

        tessellate_axes_recursive(sb, &inset_spec.axes, &inset_layout.axes)?;

        if matches!(inset_spec.axes.projection, AxesProjection::Cartesian2D)
            && inset_spec.axes.config.spines.is_none()
        {
            let ipb = inset_layout.axes.plot_box;
            sb.begin_2d(None);
            sb.b2.push_rect_outline(
                ipb.x,
                ipb.y,
                ipb.width,
                ipb.height,
                sb.theme.axes_linewidth,
                color_to_arr(sb.theme.axes_edgecolor, 1.0),
            );
            sb.flush_2d();
        }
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
        border_color: None,
        border_width_pt: 0.0,
        bbox: None,
        linespacing: None,
        italic: false,
    });
}

fn collect_annotations(sb: &mut SceneBuilder<'_>, ax: &AxesSpec, al: &AxesLayout) {
    let mut collect_for_axes = |target_ax: &AxesSpec,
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
        let polar_mapper =
            tessellate_v2::PolarMapper::from_axes(al.plot_box, al.y_bounds, target_ax);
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
                    AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                        mapper.map_point(ann.x, ann.y)
                    }
                    AxesProjection::Polar => polar_mapper.map_polar(ann.x, ann.y),
                    AxesProjection::Geo {
                        projection,
                        center_lon,
                        ..
                    } => project_lonlat_shifted(ann.x, ann.y, *projection, *center_lon).and_then(
                        |[mx, my]| {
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
                        },
                    ),
                    AxesProjection::Taylor {
                        quadrant, std_max, ..
                    } => {
                        let mut tm =
                            tessellate_v3::TaylorMapper::new(al.plot_box, al.y_bounds, *quadrant);
                        if let Some(smax) = std_max.filter(|v| v.is_finite() && *v > 0.0) {
                            tm.smax = smax;
                        }
                        tm.map_xy(ann.x, ann.y)
                    }
                    AxesProjection::ThreeD(_) | AxesProjection::Globe3D { .. } => None,
                }
            };
            if let Some((px, py)) = pos {
                let clip = if ann.in_axes_fraction {
                    None
                } else {
                    Some(al.plot_box)
                };
                tessellate_single_annotation(sb, ann, px, py, clip);
            }
        }
    };

    collect_for_axes(ax, al.x_bounds, al.y_bounds);
    if let (Some(tx), Some(tl)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        collect_for_axes(tx, al.x_bounds, tl.bounds);
    }
    if let (Some(ty), Some(tl)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        collect_for_axes(ty, tl.bounds, al.y_bounds);
    }
    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        match kind {
            TwinKind::TwinX => collect_for_axes(twin, al.x_bounds, tl.bounds),
            TwinKind::TwinY => collect_for_axes(twin, tl.bounds, al.y_bounds),
        }
    }
}

fn tessellate_single_annotation(
    sb: &mut SceneBuilder<'_>,
    ann: &plotato_core::AnnotationSpec,
    px: f64,
    py: f64,
    clip: Option<Rect>,
) {
    if ann.text.is_empty() || !px.is_finite() || !py.is_finite() {
        return;
    }
    let theme = sb.theme;
    let fs = ann.font_size.unwrap_or(theme.font_size);
    let rot = if ann.rotation_deg.is_finite() {
        ann.rotation_deg
    } else {
        0.0
    };
    let n_lines = ann.text.split('\n').count().max(1);
    let ls = ann
        .linespacing
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(plotato_style::DEFAULT_LINESPACING);
    let cy_offset =
        plotato_style::valign_center_y_with_linespacing(0.0, ann.valign, fs, n_lines, ls);
    let (sin_t, cos_t) = rot.to_radians().sin_cos();
    let rotate_pt = |lx: f64, ly: f64| -> (f64, f64) {
        (px + lx * cos_t - ly * sin_t, py + lx * sin_t + ly * cos_t)
    };
    if ann.bbox_facecolor.is_some() || ann.bbox_edgecolor.is_some() {
        let fam_stack = theme.font_family_stack();
        let (tw, th) = crate::text::measure_text_box_pt_styled(
            &ann.text,
            fs,
            ann.font_weight,
            ann.italic,
            ls,
            fam_stack.as_ref(),
        );
        let pad = if ann.bbox_pad.is_finite() && ann.bbox_pad > 0.0 {
            ann.bbox_pad
        } else {
            0.0
        };
        let (lx0, lx1) = match ann.align {
            TextAlign::Left => (-pad, tw + pad),
            TextAlign::Center => (-0.5 * tw - pad, 0.5 * tw + pad),
            TextAlign::Right => (-tw - pad, pad),
        };
        let ly0 = cy_offset - 0.5 * th - pad;
        let ly1 = cy_offset + 0.5 * th + pad;
        let bbox_lw = ann
            .bbox_linewidth
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.75);
        let rad = ann
            .bbox_radius_pt
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0);
        sb.begin_2d(clip);
        if rad > 0.0 {
            let local_rect = Rect::new(lx0, ly0, (lx1 - lx0).max(0.0), (ly1 - ly0).max(0.0));
            let poly: Vec<(f64, f64)> = rounded_rect_pts_2d(local_rect, rad)
                .into_iter()
                .map(|(lx, ly)| rotate_pt(lx, ly))
                .collect();
            if let Some(fc) = ann.bbox_facecolor {
                let fc_arr = color_to_arr(fc, 1.0);
                if fc_arr[3] > 0.0 {
                    sb.b2.push_convex_poly(&poly, fc_arr);
                }
            }
            if let Some(ec) = ann.bbox_edgecolor
                && bbox_lw > 0.0
            {
                let ec_arr = color_to_arr(ec, 1.0);
                if ec_arr[3] > 0.0 && !poly.is_empty() {
                    let mut closed = poly;
                    closed.push(closed[0]);
                    sb.b2.push_solid_polyline(&closed, bbox_lw, ec_arr);
                }
            }
        } else {
            let c0 = rotate_pt(lx0, ly0);
            let c1 = rotate_pt(lx1, ly0);
            let c2 = rotate_pt(lx1, ly1);
            let c3 = rotate_pt(lx0, ly1);
            if let Some(fc) = ann.bbox_facecolor {
                let fc_arr = color_to_arr(fc, 1.0);
                if fc_arr[3] > 0.0 {
                    sb.b2.push_quad(c0, c1, c2, c3, fc_arr);
                }
            }
            if let Some(ec) = ann.bbox_edgecolor
                && bbox_lw > 0.0
            {
                let ec_arr = color_to_arr(ec, 1.0);
                if ec_arr[3] > 0.0 {
                    sb.b2
                        .push_solid_polyline(&[c0, c1, c2, c3, c0], bbox_lw, ec_arr);
                }
            }
        }
        sb.flush_2d();
    }
    let (label_x, label_y) = rotate_pt(0.0, cy_offset);
    sb.labels.push(TextLabel {
        text: ann.text.clone(),
        x_pt: label_x,
        y_pt: label_y,
        font_size_pt: fs,
        weight: ann.font_weight,
        italic: ann.italic,
        color: ann.color.unwrap_or(theme.label_color),
        align: ann.align,
        rotation_deg: rot,
        border_color: ann.border_color,
        border_width_pt: if ann.border_width.is_finite() && ann.border_width > 0.0 {
            ann.border_width
        } else {
            0.0
        },
        bbox: None,
        linespacing: ann.linespacing,
    });
}

fn tessellate_interleaved_series_and_patches_2d(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    let max_bg_raster_z = ax
        .series
        .iter()
        .filter(|s| {
            matches!(
                s,
                SeriesSpec::Image { .. }
                    | SeriesSpec::QuadMesh { .. }
                    | SeriesSpec::GeoRaster { .. }
                    | SeriesSpec::Contour { filled: true, .. }
            ) && series_zorder(s) <= 1
        })
        .map(series_zorder)
        .max();
    if !ax.patches.is_empty() {
        if max_bg_raster_z.is_some() {
            tessellate_v2::tessellate_span_reference_patches_2d(
                sb,
                &ax.patches,
                mapper,
                ax.config.hatch,
            );
        } else {
            tessellate_v2::tessellate_reference_patches_2d(
                sb,
                &ax.patches,
                mapper,
                ax.config.hatch,
            );
        }
    }
    if !ax.series.is_empty() || ax.patches.iter().any(|p| p.zorder().is_some()) {
        let mut items: Vec<(i32, u8, usize)> =
            Vec::with_capacity(ax.series.len() + ax.patches.len());
        for (i, s) in ax.series.iter().enumerate() {
            items.push((series_zorder(s), 1, i));
        }
        for (j, p) in ax.patches.iter().enumerate() {
            if let Some(z) = p.zorder() {
                let kind = if p.is_reference() { 0 } else { 3 };
                items.push((z, kind, j));
            } else if let Some(bg_z) = max_bg_raster_z
                && matches!(
                    p,
                    plotato_core::PatchSpec::HLine { .. } | plotato_core::PatchSpec::VLine { .. }
                )
            {
                items.push((bg_z, 2, j));
            }
        }
        items.sort_by_key(|&(z, kind, _)| (z, kind));
        for (_, kind, idx) in items {
            if kind == 1 {
                tessellate_series_2d(
                    sb,
                    &ax.series[idx],
                    mapper,
                    &ax.config.color_norm,
                    ax.config.hatch,
                )?;
            } else {
                tessellate_v2::tessellate_patches_2d(
                    sb,
                    std::slice::from_ref(&ax.patches[idx]),
                    mapper,
                    ax.config.hatch,
                );
            }
        }
    }
    if !ax.patches.is_empty() {
        tessellate_v2::tessellate_shape_patches_2d(sb, &ax.patches, mapper, ax.config.hatch);
    }
    Ok(())
}

fn tessellate_axes_2d(
    sb: &mut SceneBuilder<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let theme = sb.theme;
    let is_pie_only = !ax.series.is_empty()
        && ax
            .series
            .iter()
            .all(|s| matches!(s, SeriesSpec::Pie { .. }));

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
    sb.begin_2d_kind(Some(pb), Batch2DKind::Static);
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    sb.b2
        .push_rect(pb.x, pb.y, pb.width, pb.height, color_to_arr(bg, 1.0));

    let is_wcs = matches!(ax.projection, AxesProjection::Wcs(_));
    if !is_pie_only && !is_wcs {
        let minor_alpha_ov = sb
            .spec
            .theme_override
            .as_ref()
            .and_then(|o| o.grid_minor_alpha);
        let grid_start = sb.b2.idx_pos();
        sb.begin_2d_kind(Some(pb), Batch2DKind::Grid(ax.id));
        tessellate_cartesian_grid(
            &mut sb.b2,
            pb,
            ax,
            &al.x_ticks,
            &al.y_ticks,
            al.grid_minor_x,
            al.grid_minor_y,
            theme,
            minor_alpha_ov,
            &mapper,
        );
        if sb.b2.idx_pos() == grid_start {
            sb.begin_2d_kind(Some(pb), Batch2DKind::Static);
        }
    }

    sb.set_active_data_axes(Some(ax.id), Some(pb));
    tessellate_interleaved_series_and_patches_2d(sb, ax, &mapper)?;
    sb.set_active_data_axes(None, Some(pb));

    if let Some(ext) = &ax.external_image {
        let target_rect = if ext.box_outer { al.outer_box } else { pb };
        emit_external_png_overlay(sb, &ext.png_base64, target_rect, ext.alpha);
    }

    // Curved celestial graticule + secondary frame overlays + beam/scalebar for FITS WCS axes
    if let AxesProjection::Wcs(wcs) = &ax.projection {
        let has_img = ax.series.iter().any(|s| {
            matches!(
                s,
                SeriesSpec::Image { .. }
                    | SeriesSpec::GeoRaster { .. }
                    | SeriesSpec::QuadMesh { .. }
            )
        });
        if (wcs.show_grid && wcs.grid_alpha > 0.0)
            || wcs
                .overlays
                .iter()
                .any(|o| o.show_grid && o.grid_alpha > 0.0)
        {
            sb.begin_2d_kind(Some(pb), Batch2DKind::Grid(ax.id));
            tessellate_wcs_graticules(
                &mut sb.b2,
                wcs,
                al.x_bounds,
                al.y_bounds,
                ax.config.invert_x,
                ax.config.invert_y,
                has_img,
                theme,
                &mapper,
                false,
            );
            sb.begin_2d_kind(Some(pb), Batch2DKind::Static);
        }
        if let Some(beam) = &wcs.beam {
            tessellate_wcs_beam(&mut sb.b2, wcs, beam, ax, al, has_img, theme);
        }
        if let Some(scalebar) = &wcs.scalebar {
            tessellate_wcs_scalebar(
                &mut sb.b2,
                &mut sb.labels,
                wcs,
                scalebar,
                al,
                has_img,
                theme,
            );
        }
    }

    // Twin X series & patches (shares host X, uses twin Y bounds)
    let twin_x_mapper = if let (Some(tx), Some(tl)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        let tm = DataMapper2D {
            plot_box: pb,
            x_bounds: al.x_bounds,
            y_bounds: tl.bounds,
            xscale: &ax.config.xscale,
            yscale: &tx.config.yscale,
            invert_x: ax.config.invert_x,
            invert_y: tx.config.invert_y,
        };
        tessellate_interleaved_series_and_patches_2d(sb, tx, &tm)?;
        Some(tm.y_bounds)
    } else {
        None
    };

    // Twin Y series & patches (shares host Y, uses twin X bounds)
    let twin_y_mapper = if let (Some(ty), Some(tl)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        let tm = DataMapper2D {
            plot_box: pb,
            x_bounds: tl.bounds,
            y_bounds: al.y_bounds,
            xscale: &ty.config.xscale,
            yscale: &ax.config.yscale,
            invert_x: ty.config.invert_x,
            invert_y: ax.config.invert_y,
        };
        tessellate_interleaved_series_and_patches_2d(sb, ty, &tm)?;
        Some(tm.x_bounds)
    } else {
        None
    };

    // Extra twins series & patches (independent y_bounds for TwinX, independent x_bounds for TwinY)
    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        let tm = match kind {
            TwinKind::TwinX => DataMapper2D {
                plot_box: pb,
                x_bounds: al.x_bounds,
                y_bounds: tl.bounds,
                xscale: &ax.config.xscale,
                yscale: &twin.config.yscale,
                invert_x: ax.config.invert_x,
                invert_y: twin.config.invert_y,
            },
            TwinKind::TwinY => DataMapper2D {
                plot_box: pb,
                x_bounds: tl.bounds,
                y_bounds: al.y_bounds,
                xscale: &twin.config.xscale,
                yscale: &ax.config.yscale,
                invert_x: twin.config.invert_x,
                invert_y: ax.config.invert_y,
            },
        };
        tessellate_interleaved_series_and_patches_2d(sb, twin, &tm)?;
    }

    sb.flush_2d();

    // 2. Spines & ticks (unclipped so outward ticks & spine caps draw cleanly)
    sb.begin_2d(None);
    if !is_pie_only {
        let spines = ax.config.spines.unwrap_or(theme.axes_spines);
        let x_sb = al.spine_x_bounds.or(ax.config.x_bounds);
        let y_sb = al.spine_y_bounds.or(ax.config.y_bounds);
        let (sx0, sx1, x_bounded) = resolve_spine_x_span(pb, x_sb, &mapper);
        let (sy0, sy1, y_bounded) = resolve_spine_y_span(pb, y_sb, &mapper);
        let has_left_offset = al.spine_offsets.iter().any(|o| o.side == Side::Left);
        let has_bottom_offset = al.spine_offsets.iter().any(|o| o.side == Side::Bottom);
        let x_spine_y = if has_bottom_offset {
            resolve_spine_coord(pb, Side::Bottom, &al.spine_offsets)
        } else {
            resolve_x_spine_y(pb, al.x_spine_loc.as_deref(), &mapper)
        };
        let y_spine_x = if has_left_offset {
            resolve_spine_coord(pb, Side::Left, &al.spine_offsets)
        } else {
            resolve_y_spine_x(pb, al.y_spine_loc.as_deref(), &mapper)
        };
        let top_spine_y = resolve_spine_coord(pb, Side::Top, &al.spine_offsets);
        let right_spine_x = resolve_spine_coord(pb, Side::Right, &al.spine_offsets);

        let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
        let x_edge_col = color_to_arr(ax.config.x_color.unwrap_or(theme.axes_edgecolor), 1.0);
        let y_edge_col = color_to_arr(ax.config.y_color.unwrap_or(theme.axes_edgecolor), 1.0);
        let uniform_accent = ax.config.x_color.is_some()
            && ax.config.y_color.is_some()
            && ax.config.x_color == ax.config.y_color;
        let x_on_top_spine = al.x_tick_loc == Some(Side::Top);
        let y_on_right_spine = al.y_tick_loc == Some(Side::Right);
        let max_spine_lw = (pb.width.min(pb.height) * 0.2).max(1.0);
        let raw_spine_lw = al
            .spine_linewidth
            .or(ax.config.spine_linewidth)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.axes_linewidth);
        let resolve_side_lw = |side_ov: Option<f64>| -> f64 {
            let raw = side_ov
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(raw_spine_lw);
            if raw.is_finite() && raw > 0.0 {
                raw.min(max_spine_lw)
            } else {
                0.0
            }
        };
        let lw_left = resolve_side_lw(al.spine_lw_left.or(ax.config.spine_lw_left));
        let lw_right = resolve_side_lw(al.spine_lw_right.or(ax.config.spine_lw_right));
        let lw_bottom = resolve_side_lw(al.spine_lw_bottom.or(ax.config.spine_lw_bottom));
        let lw_top = resolve_side_lw(al.spine_lw_top.or(ax.config.spine_lw_top));

        let lc = ax
            .config
            .spine_color_left
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or(if uniform_accent {
                y_edge_col
            } else if y_on_right_spine {
                edge_col
            } else {
                y_edge_col
            });
        let bc = ax
            .config
            .spine_color_bottom
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or(if uniform_accent {
                x_edge_col
            } else if x_on_top_spine {
                edge_col
            } else {
                x_edge_col
            });
        let tc = ax
            .config
            .spine_color_top
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or(if uniform_accent || x_on_top_spine {
                x_edge_col
            } else {
                edge_col
            });
        let rc = ax
            .config
            .spine_color_right
            .map(|c| color_to_arr(c, 1.0))
            .unwrap_or(if uniform_accent || y_on_right_spine {
                y_edge_col
            } else {
                edge_col
            });

        if spines.left && lw_left > 0.0 && lc[3] > 0.0 {
            let hw = 0.5 * lw_left;
            let sy_d0 = if y_bounded { sy0 } else { sy0 - hw };
            let sy_d1 = if y_bounded { sy1 } else { sy1 + hw };
            if sy_d1 > sy_d0 {
                sb.b2
                    .push_line_segment(y_spine_x, sy_d0, y_spine_x, sy_d1, lw_left, lc);
            }
        }
        if spines.bottom && lw_bottom > 0.0 && bc[3] > 0.0 {
            let hw = 0.5 * lw_bottom;
            let sx_d0 = if x_bounded { sx0 } else { sx0 - hw };
            let sx_d1 = if x_bounded { sx1 } else { sx1 + hw };
            if sx_d1 > sx_d0 {
                sb.b2
                    .push_line_segment(sx_d0, x_spine_y, sx_d1, x_spine_y, lw_bottom, bc);
            }
        }
        if spines.top && lw_top > 0.0 && tc[3] > 0.0 {
            let hw = 0.5 * lw_top;
            let sx_d0 = if x_bounded { sx0 } else { sx0 - hw };
            let sx_d1 = if x_bounded { sx1 } else { sx1 + hw };
            if sx_d1 > sx_d0 {
                sb.b2
                    .push_line_segment(sx_d0, top_spine_y, sx_d1, top_spine_y, lw_top, tc);
            }
        }
        if spines.right && lw_right > 0.0 && rc[3] > 0.0 {
            let hw = 0.5 * lw_right;
            let sy_d0 = if y_bounded { sy0 } else { sy0 - hw };
            let sy_d1 = if y_bounded { sy1 } else { sy1 + hw };
            if sy_d1 > sy_d0 {
                sb.b2
                    .push_line_segment(right_spine_x, sy_d0, right_spine_x, sy_d1, lw_right, rc);
            }
        }

        sb.begin_2d_kind(None, Batch2DKind::Ticks(ax.id));
        let tick_labels_start = sb.labels.len();
        tessellate_cartesian_ticks(
            &mut sb.b2,
            &mut sb.labels,
            pb,
            ax,
            &al.x_ticks,
            &al.y_ticks,
            al.show_x_ticklabels,
            al.show_y_ticklabels,
            al.tick_rotation_x,
            al.tick_rotation_y,
            (sx0, sx1),
            (sy0, sy1),
            x_spine_y,
            y_spine_x,
            al.x_tick_loc,
            al.y_tick_loc,
            al.tick_dir_x,
            al.tick_dir_y,
            al.tick_label_size_x,
            al.tick_label_size_y,
            theme,
            &mapper,
        );
        let tick_labels_end = sb.labels.len();
        if tick_labels_end > tick_labels_start {
            sb.tick_label_ranges
                .push((ax.id, tick_labels_start..tick_labels_end));
        }
        sb.begin_2d_kind(None, Batch2DKind::Static);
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

    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        match kind {
            TwinKind::TwinX => {
                let tm = DataMapper2D {
                    plot_box: pb,
                    x_bounds: al.x_bounds,
                    y_bounds: tl.bounds,
                    xscale: &ax.config.xscale,
                    yscale: &twin.config.yscale,
                    invert_x: ax.config.invert_x,
                    invert_y: twin.config.invert_y,
                };
                tessellate_v2::tessellate_twin_x_chrome(sb, pb, twin, tl, &tm);
            }
            TwinKind::TwinY => {
                let tm = DataMapper2D {
                    plot_box: pb,
                    x_bounds: tl.bounds,
                    y_bounds: al.y_bounds,
                    xscale: &twin.config.xscale,
                    yscale: &ax.config.yscale,
                    invert_x: twin.config.invert_x,
                    invert_y: ax.config.invert_y,
                };
                tessellate_v2::tessellate_twin_y_chrome(sb, pb, twin, tl, &tm);
            }
        }
    }

    tessellate_v3::tessellate_secondary_axes(sb, ax, al);

    sb.flush_2d();

    Ok(())
}

#[inline]
pub(crate) fn resolve_spine_x_span(
    pb: Rect,
    spine_x_bounds: Option<(f64, f64)>,
    mapper: &DataMapper2D<'_>,
) -> (f64, f64, bool) {
    if let Some((bx0, bx1)) = spine_x_bounds {
        let mx0 = mapper.map_x(bx0);
        let mx1 = mapper.map_x(bx1);
        if mx0.is_finite() && mx1.is_finite() {
            let lo = mx0.min(mx1).clamp(pb.x, pb.right());
            let hi = mx0.max(mx1).clamp(pb.x, pb.right());
            return (lo, hi, true);
        }
    }
    (pb.x, pb.right(), false)
}

#[inline]
pub(crate) fn resolve_spine_y_span(
    pb: Rect,
    spine_y_bounds: Option<(f64, f64)>,
    mapper: &DataMapper2D<'_>,
) -> (f64, f64, bool) {
    if let Some((by0, by1)) = spine_y_bounds {
        let my0 = mapper.map_y(by0);
        let my1 = mapper.map_y(by1);
        if my0.is_finite() && my1.is_finite() {
            let lo = my0.min(my1).clamp(pb.y, pb.bottom());
            let hi = my0.max(my1).clamp(pb.y, pb.bottom());
            return (lo, hi, true);
        }
    }
    (pb.y, pb.bottom(), false)
}

#[inline]
pub(crate) fn resolve_x_spine_y(
    pb: Rect,
    x_spine_loc: Option<&str>,
    mapper: &DataMapper2D<'_>,
) -> f64 {
    match x_spine_loc
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("zero") => {
            let py = mapper.map_y(0.0);
            if py.is_finite() {
                py.clamp(pb.y, pb.bottom())
            } else {
                pb.bottom()
            }
        }
        Some("center" | "centre") => pb.center_y(),
        Some("top") => pb.y,
        _ => pb.bottom(),
    }
}

#[inline]
pub(crate) fn resolve_y_spine_x(
    pb: Rect,
    y_spine_loc: Option<&str>,
    mapper: &DataMapper2D<'_>,
) -> f64 {
    match y_spine_loc
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("zero") => {
            let px = mapper.map_x(0.0);
            if px.is_finite() {
                px.clamp(pb.x, pb.right())
            } else {
                pb.x
            }
        }
        Some("center" | "centre") => pb.center_x(),
        Some("right") => pb.right(),
        _ => pb.x,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_cartesian_grid(
    b2: &mut MeshBuilder2D,
    pb: Rect,
    ax: &AxesSpec,
    x_ticks: &TickResult,
    y_ticks: &TickResult,
    grid_minor_x: bool,
    grid_minor_y: bool,
    theme: &Theme,
    minor_alpha_override: Option<f32>,
    mapper: &DataMapper2D<'_>,
) {
    let eff_grid_ls_base = ax.config.grid_linestyle.unwrap_or(theme.grid_linestyle);
    let eff_grid_lw_base = ax
        .config
        .grid_linewidth
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.grid_linewidth);
    let eff_grid_alpha_base = ax
        .config
        .grid_alpha
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(theme.grid_alpha);
    let eff_grid_color_base = ax.config.grid_color.unwrap_or(theme.grid_color);

    let grid_ls_x = ax.config.grid_linestyle_x.unwrap_or(eff_grid_ls_base);
    let grid_lw_x = ax
        .config
        .grid_linewidth_x
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(eff_grid_lw_base);
    let grid_alpha_x = ax
        .config
        .grid_alpha_x
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(eff_grid_alpha_base);
    let grid_color_x = ax.config.grid_color_x.unwrap_or(eff_grid_color_base);

    let grid_ls_y = ax.config.grid_linestyle_y.unwrap_or(eff_grid_ls_base);
    let grid_lw_y = ax
        .config
        .grid_linewidth_y
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(eff_grid_lw_base);
    let grid_alpha_y = ax
        .config
        .grid_alpha_y
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(eff_grid_alpha_base);
    let grid_color_y = ax.config.grid_color_y.unwrap_or(eff_grid_color_base);

    let show_grid_x = ax.config.grid_x.unwrap_or(theme.axes_grid);
    let show_grid_y = ax.config.grid_y.unwrap_or(theme.axes_grid);
    if show_grid_x && grid_ls_x != LineStyle::None && grid_lw_x > 0.0 && grid_alpha_x > 0.0 {
        let grid_col = color_to_arr(grid_color_x, grid_alpha_x);
        for t in &x_ticks.major {
            let px = mapper.map_x(t.value);
            if px.is_finite() && px >= pb.x - 0.5 && px <= pb.right() + 0.5 {
                b2.push_polyline(
                    &[(px, pb.y), (px, pb.bottom())],
                    grid_lw_x,
                    grid_ls_x,
                    grid_col,
                );
            }
        }
    }
    if show_grid_y && grid_ls_y != LineStyle::None && grid_lw_y > 0.0 && grid_alpha_y > 0.0 {
        let grid_col = color_to_arr(grid_color_y, grid_alpha_y);
        for t in &y_ticks.major {
            let py = mapper.map_y(t.value);
            if py.is_finite() && py >= pb.y - 0.5 && py <= pb.bottom() + 0.5 {
                b2.push_polyline(
                    &[(pb.x, py), (pb.right(), py)],
                    grid_lw_y,
                    grid_ls_y,
                    grid_col,
                );
            }
        }
    }

    let minor_alpha_x = minor_alpha_override.unwrap_or(grid_alpha_x * 0.55);
    let minor_lw_x = grid_lw_x * 0.75;
    if grid_minor_x && grid_ls_x != LineStyle::None && minor_alpha_x > 0.0 && minor_lw_x > 0.0 {
        let minor_col = color_to_arr(grid_color_x, minor_alpha_x);
        for &mv in &x_ticks.minor {
            let px = mapper.map_x(mv);
            if px.is_finite() && px >= pb.x - 0.5 && px <= pb.right() + 0.5 {
                b2.push_polyline(
                    &[(px, pb.y), (px, pb.bottom())],
                    minor_lw_x,
                    grid_ls_x,
                    minor_col,
                );
            }
        }
    }
    let minor_alpha_y = minor_alpha_override.unwrap_or(grid_alpha_y * 0.55);
    let minor_lw_y = grid_lw_y * 0.75;
    if grid_minor_y && grid_ls_y != LineStyle::None && minor_alpha_y > 0.0 && minor_lw_y > 0.0 {
        let minor_col = color_to_arr(grid_color_y, minor_alpha_y);
        for &mv in &y_ticks.minor {
            let py = mapper.map_y(mv);
            if py.is_finite() && py >= pb.y - 0.5 && py <= pb.bottom() + 0.5 {
                b2.push_polyline(
                    &[(pb.x, py), (pb.right(), py)],
                    minor_lw_y,
                    grid_ls_y,
                    minor_col,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_cartesian_ticks(
    b2: &mut MeshBuilder2D,
    labels: &mut Vec<TextLabel>,
    pb: Rect,
    ax: &AxesSpec,
    x_ticks: &TickResult,
    y_ticks: &TickResult,
    show_x_ticklabels: bool,
    show_y_ticklabels: bool,
    tick_rotation_x: f64,
    tick_rotation_y: f64,
    sx_span: (f64, f64),
    sy_span: (f64, f64),
    x_spine_y: f64,
    y_spine_x: f64,
    x_tick_loc: Option<Side>,
    y_tick_loc: Option<Side>,
    tick_dir_x: Option<TickDirection>,
    tick_dir_y: Option<TickDirection>,
    tick_label_size_x: Option<f64>,
    tick_label_size_y: Option<f64>,
    theme: &Theme,
    mapper: &DataMapper2D<'_>,
) {
    let dir_x = tick_dir_x.unwrap_or(theme.tick_direction);
    let dir_y = tick_dir_y.unwrap_or(theme.tick_direction);
    let hide_x_ticks = ax.config.xtick_loc == Some(TickLoc::Neither);
    let hide_y_ticks = ax.config.ytick_loc == Some(TickLoc::Neither);
    let major_len_x = if hide_x_ticks {
        0.0
    } else {
        ax.config
            .xtick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let major_len_y = if hide_y_ticks {
        0.0
    } else {
        ax.config
            .ytick_len_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.tick_major_size)
    };
    let raw_major_w_x = ax
        .config
        .xtick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let raw_major_w_y = ax
        .config
        .ytick_width_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_width);
    let x_major_px: Vec<f64> = x_ticks
        .major
        .iter()
        .map(|t| mapper.map_x(t.value))
        .filter(|px| px.is_finite() && *px >= sx_span.0 - 0.5 && *px <= sx_span.1 + 0.5)
        .collect();
    let y_major_py: Vec<f64> = y_ticks
        .major
        .iter()
        .map(|t| mapper.map_y(t.value))
        .filter(|py| py.is_finite() && *py >= sy_span.0 - 0.5 && *py <= sy_span.1 + 0.5)
        .collect();
    let major_w_x = clamp_tick_width_pt(raw_major_w_x, &x_major_px, pb.width);
    let major_w_y = clamp_tick_width_pt(raw_major_w_y, &y_major_py, pb.height);
    let minor_len_x = if hide_x_ticks || major_w_x <= 0.0 {
        0.0
    } else if let Some(v) = ax.config.xtick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if ax.config.xtick_len_pt.is_some() {
        major_len_x * 0.6
    } else {
        theme.tick_minor_size
    };
    let minor_len_y = if hide_y_ticks || major_w_y <= 0.0 {
        0.0
    } else if let Some(v) = ax.config.ytick_minor_len_pt.filter(|v| v.is_finite()) {
        v.max(0.0)
    } else if ax.config.ytick_len_pt.is_some() {
        major_len_y * 0.6
    } else {
        theme.tick_minor_size
    };
    let raw_minor_w_x = if major_w_x <= 0.0 {
        0.0
    } else if ax.config.xtick_width_pt.is_some() {
        (major_w_x * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let raw_minor_w_y = if major_w_y <= 0.0 {
        0.0
    } else if ax.config.ytick_width_pt.is_some() {
        (major_w_y * 0.75).max(0.25)
    } else {
        theme.tick_minor_width
    };
    let x_minor_px: Vec<f64> = x_ticks
        .minor
        .iter()
        .map(|&v| mapper.map_x(v))
        .filter(|px| px.is_finite() && *px >= sx_span.0 - 0.5 && *px <= sx_span.1 + 0.5)
        .collect();
    let y_minor_py: Vec<f64> = y_ticks
        .minor
        .iter()
        .map(|&v| mapper.map_y(v))
        .filter(|py| py.is_finite() && *py >= sy_span.0 - 0.5 && *py <= sy_span.1 + 0.5)
        .collect();
    let minor_w_x = clamp_tick_width_pt(raw_minor_w_x, &x_minor_px, pb.width);
    let minor_w_y = clamp_tick_width_pt(raw_minor_w_y, &y_minor_py, pb.height);
    let fs_x = tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let fs_y = tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_out_x = if major_w_x <= 0.0 {
        0.0
    } else {
        match dir_x {
            TickDirection::Out | TickDirection::InOut => major_len_x,
            TickDirection::In => 0.0,
        }
    };
    let tick_out_y = if major_w_y <= 0.0 {
        0.0
    } else {
        match dir_y {
            TickDirection::Out | TickDirection::InOut => major_len_y,
            TickDirection::In => 0.0,
        }
    };
    let tick_c_x = ax
        .config
        .tick_color_x
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let tick_c_y = ax
        .config
        .tick_color_y
        .or(ax.config.y_color)
        .unwrap_or(theme.tick_color);
    let minor_tick_c_x = ax.config.tick_minor_color_x.unwrap_or(tick_c_x);
    let minor_tick_c_y = ax.config.tick_minor_color_y.unwrap_or(tick_c_y);
    let tick_lbl_c_x = ax
        .config
        .tick_label_color_x
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let tick_lbl_c_y = ax
        .config
        .tick_label_color_y
        .or(ax.config.y_color)
        .unwrap_or(theme.tick_color);
    let tick_col_x = color_to_arr(tick_c_x, 1.0);
    let tick_col_y = color_to_arr(tick_c_y, 1.0);
    let minor_tick_col_x = color_to_arr(minor_tick_c_x, 1.0);
    let minor_tick_col_y = color_to_arr(minor_tick_c_y, 1.0);

    let tick_w_x_font = ax.config.tick_label_weight_x.unwrap_or(FontWeight::Normal);
    let tick_w_y_font = ax.config.tick_label_weight_y.unwrap_or(FontWeight::Normal);
    let tick_bold_x = tick_w_x_font == FontWeight::Bold;
    let tick_bold_y = tick_w_y_font == FontWeight::Bold;

    let (x_ticks_bot, x_ticks_top) = resolve_x_tick_sides(x_tick_loc, ax.config.xtick_loc);
    let (x_lbls_bot, x_lbls_top) = resolve_x_tick_label_sides(
        show_x_ticklabels,
        x_tick_loc,
        ax.config.xtick_loc,
        ax.config.xtick_label_loc,
    );
    let x_bot_y = x_spine_y;
    let x_top_y = resolve_spine_coord(pb, Side::Top, &ax.config.spine_offsets);

    for t in &x_ticks.major {
        let px = mapper.map_x(t.value);
        if !px.is_finite() || px < sx_span.0 - 0.5 || px > sx_span.1 + 0.5 {
            continue;
        }
        if major_len_x > 0.0 && major_w_x > 0.0 {
            if x_ticks_bot {
                let (y1, y2) = tick_endpoints(x_bot_y, major_len_x, dir_x, true);
                b2.push_line_segment(px, y1, px, y2, major_w_x, tick_col_x);
            }
            if x_ticks_top {
                let (y1, y2) = tick_endpoints(x_top_y, major_len_x, dir_x, false);
                b2.push_line_segment(px, y1, px, y2, major_w_x, tick_col_x);
            }
        }

        if (x_lbls_bot || x_lbls_top) && !t.label.is_empty() {
            let (_, th) = estimate_text_size(&t.label, fs_x, tick_bold_x);
            let rot = if tick_rotation_x.is_finite() {
                tick_rotation_x
            } else {
                0.0
            };
            let cos_t = rot.to_radians().cos().abs();
            if x_lbls_bot {
                let out_off = if x_ticks_bot { tick_out_x } else { 0.0 };
                let ay = x_bot_y + out_off + theme.tick_major_pad + 0.5 * th * cos_t;
                let al = if rot > 1e-6 {
                    TextAlign::Left
                } else if rot < -1e-6 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: px,
                    y_pt: ay,
                    font_size_pt: fs_x,
                    weight: tick_w_x_font,
                    color: tick_lbl_c_x,
                    align: al,
                    rotation_deg: rot,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
            if x_lbls_top {
                let out_off = if x_ticks_top { tick_out_x } else { 0.0 };
                let ay = x_top_y - out_off - theme.tick_major_pad - 0.5 * th * cos_t;
                let al = if rot > 1e-6 {
                    TextAlign::Right
                } else if rot < -1e-6 {
                    TextAlign::Left
                } else {
                    TextAlign::Center
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: px,
                    y_pt: ay,
                    font_size_pt: fs_x,
                    weight: tick_w_x_font,
                    color: tick_lbl_c_x,
                    align: al,
                    rotation_deg: rot,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
        }
    }

    if ax.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible)
        && minor_len_x > 0.0
        && minor_w_x > 0.0
        && (x_ticks_bot || x_ticks_top)
    {
        for &mv in &x_ticks.minor {
            let px = mapper.map_x(mv);
            if !px.is_finite() || px < sx_span.0 - 0.5 || px > sx_span.1 + 0.5 {
                continue;
            }
            if x_ticks_bot {
                let (y1, y2) = tick_endpoints(x_bot_y, minor_len_x, dir_x, true);
                b2.push_line_segment(px, y1, px, y2, minor_w_x, minor_tick_col_x);
            }
            if x_ticks_top {
                let (y1, y2) = tick_endpoints(x_top_y, minor_len_x, dir_x, false);
                b2.push_line_segment(px, y1, px, y2, minor_w_x, minor_tick_col_x);
            }
        }
    }

    let (y_ticks_left, y_ticks_right) = resolve_y_tick_sides(y_tick_loc, ax.config.ytick_loc);
    let (y_lbls_left, y_lbls_right) = resolve_y_tick_label_sides(
        show_y_ticklabels,
        y_tick_loc,
        ax.config.ytick_loc,
        ax.config.ytick_label_loc,
    );
    let y_left_x = y_spine_x;
    let y_right_x = resolve_spine_coord(pb, Side::Right, &ax.config.spine_offsets);

    for t in &y_ticks.major {
        let py = mapper.map_y(t.value);
        if !py.is_finite() || py < sy_span.0 - 0.5 || py > sy_span.1 + 0.5 {
            continue;
        }
        if major_len_y > 0.0 && major_w_y > 0.0 {
            if y_ticks_left {
                let (x1, x2) = tick_endpoints(y_left_x, major_len_y, dir_y, false);
                b2.push_line_segment(x1, py, x2, py, major_w_y, tick_col_y);
            }
            if y_ticks_right {
                let (x1, x2) = tick_endpoints(y_right_x, major_len_y, dir_y, true);
                b2.push_line_segment(x1, py, x2, py, major_w_y, tick_col_y);
            }
        }

        if (y_lbls_left || y_lbls_right) && !t.label.is_empty() {
            let rot = if tick_rotation_y.is_finite() {
                tick_rotation_y
            } else {
                0.0
            };
            let (_, th) = estimate_text_size(&t.label, fs_y, tick_bold_y);
            let sin_t = rot.to_radians().sin().abs();
            if y_lbls_left {
                let out_off = if y_ticks_left { tick_out_y } else { 0.0 };
                let (label_x, align) = if (rot.abs() - 90.0).abs() < 1.0 {
                    (
                        y_left_x - out_off - theme.tick_major_pad - 0.5 * th,
                        TextAlign::Center,
                    )
                } else {
                    (
                        y_left_x - out_off - theme.tick_major_pad - 0.5 * th * sin_t,
                        TextAlign::Right,
                    )
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: label_x,
                    y_pt: py,
                    font_size_pt: fs_y,
                    weight: tick_w_y_font,
                    color: tick_lbl_c_y,
                    align,
                    rotation_deg: rot,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
            if y_lbls_right {
                let out_off = if y_ticks_right { tick_out_y } else { 0.0 };
                let (label_x, align) = if (rot.abs() - 90.0).abs() < 1.0 {
                    (
                        y_right_x + out_off + theme.tick_major_pad + 0.5 * th,
                        TextAlign::Center,
                    )
                } else {
                    (
                        y_right_x + out_off + theme.tick_major_pad + 0.5 * th * sin_t,
                        TextAlign::Left,
                    )
                };
                labels.push(TextLabel {
                    text: t.label.clone(),
                    x_pt: label_x,
                    y_pt: py,
                    font_size_pt: fs_y,
                    weight: tick_w_y_font,
                    color: tick_lbl_c_y,
                    align,
                    rotation_deg: rot,
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
        }
    }

    if ax.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible)
        && minor_len_y > 0.0
        && minor_w_y > 0.0
        && (y_ticks_left || y_ticks_right)
    {
        for &mv in &y_ticks.minor {
            let py = mapper.map_y(mv);
            if !py.is_finite() || py < sy_span.0 - 0.5 || py > sy_span.1 + 0.5 {
                continue;
            }
            if y_ticks_left {
                let (x1, x2) = tick_endpoints(y_left_x, minor_len_y, dir_y, false);
                b2.push_line_segment(x1, py, x2, py, minor_w_y, minor_tick_col_y);
            }
            if y_ticks_right {
                let (x1, x2) = tick_endpoints(y_right_x, minor_len_y, dir_y, true);
                b2.push_line_segment(x1, py, x2, py, minor_w_y, minor_tick_col_y);
            }
        }
    }
}

fn clamp_tick_width_pt(raw_w: f64, tick_positions: &[f64], axis_span_pt: f64) -> f64 {
    if !raw_w.is_finite() || raw_w <= 0.0 {
        return 0.0;
    }
    let mut min_gap = f64::INFINITY;
    if tick_positions.len() >= 2 {
        let mut sorted = tick_positions.to_vec();
        sorted.sort_by(f64::total_cmp);
        for w in sorted.windows(2) {
            let g = (w[1] - w[0]).abs();
            if g > 1e-3 {
                min_gap = min_gap.min(g);
            }
        }
    }
    let span_cap = (axis_span_pt * 0.12).max(1.0);
    let gap_cap = if min_gap.is_finite() {
        (min_gap * 0.4).max(1.0)
    } else {
        span_cap
    };
    raw_w.min(gap_cap).min(span_cap).min(8.0)
}

pub(crate) fn tick_endpoints(
    pos: f64,
    size: f64,
    dir: TickDirection,
    positive_outward: bool,
) -> (f64, f64) {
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
        | SeriesSpec::GeoRaster { zorder, .. }
        | SeriesSpec::QuadMesh { zorder, .. }
        | SeriesSpec::Contour { zorder, .. }
        | SeriesSpec::Quiver { zorder, .. }
        | SeriesSpec::HexBin { zorder, .. }
        | SeriesSpec::Stem { zorder, .. }
        | SeriesSpec::Pie { zorder, .. }
        | SeriesSpec::StreamPlot { zorder, .. }
        | SeriesSpec::Barbs { zorder, .. }
        | SeriesSpec::TriColor { zorder, .. }
        | SeriesSpec::TriContour { zorder, .. } => *zorder,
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
    default_hatch: HatchPattern,
) -> Result<(), WgpuError> {
    let theme = sb.theme;
    match series {
        SeriesSpec::Line {
            x,
            y,
            color,
            linewidth,
            linestyle,
            dash_pattern,
            dash_offset,
            capstyle,
            marker,
            markersize,
            markerfacecolor,
            markeredgecolor,
            markeredgewidth,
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
                dash_pattern.as_deref(),
                *dash_offset,
                *capstyle,
                *marker,
                *markersize,
                *markerfacecolor,
                *markeredgecolor,
                *markeredgewidth,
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
            hatch,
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
                tessellate_v3::effective_hatch(*hatch, default_hatch),
                mapper,
                theme,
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
            hatch,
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
                tessellate_v3::effective_hatch(*hatch, default_hatch),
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
            hatch,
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
                tessellate_v3::effective_hatch(*hatch, default_hatch),
                mapper,
                theme,
            );
        }
        SeriesSpec::ViolinPlot {
            groups,
            positions,
            width,
            horizontal,
            side,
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
                *side,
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
            hatch,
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
                tessellate_v3::effective_hatch(*hatch, default_hatch),
                mapper,
                theme,
            );
        }
        SeriesSpec::ErrorBar {
            x,
            y,
            xerr,
            yerr,
            xerr_low,
            yerr_low,
            color,
            ecolor,
            linewidth,
            elinewidth,
            capsize,
            capthick,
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
                xerr_low.as_deref(),
                yerr_low.as_deref(),
                *color,
                *ecolor,
                *linewidth,
                *elinewidth,
                *capsize,
                *capthick,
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
                sb,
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
        SeriesSpec::GeoRaster {
            values,
            rgba,
            nrows,
            ncols,
            x_bounds,
            y_bounds,
            colormap,
            vmin,
            vmax,
            interpolation,
            alpha,
            source_crs,
            affine,
            ..
        } => {
            tessellate_geo_raster(
                sb,
                values,
                rgba.as_deref(),
                *nrows,
                *ncols,
                *x_bounds,
                *y_bounds,
                colormap,
                *vmin,
                *vmax,
                color_norm,
                *interpolation,
                *alpha,
                *source_crs,
                *affine,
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
            edgecolor,
            linewidth,
            ..
        } => {
            tessellate_quadmesh(
                sb, x_edges, y_edges, z, *nrows, *ncols, colormap, *vmin, *vmax, color_norm,
                *alpha, *edgecolor, *linewidth, mapper,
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
            extend,
            colormap,
            vmin,
            vmax,
            linewidth,
            linestyles,
            alpha,
            ..
        } => {
            let fast_lod = !sb.options.msaa;
            tessellate_contour(
                &mut sb.b2,
                sb.spec,
                x,
                y,
                z,
                *nrows,
                *ncols,
                levels,
                *filled,
                *extend,
                colormap,
                *vmin,
                *vmax,
                color_norm,
                *linewidth,
                linestyles.as_deref(),
                *alpha,
                fast_lod,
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
                &mut sb.b2, sb.spec, x, y, *gridsize, colormap, *vmin, *vmax, norm, *alpha, mapper,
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
                sb.spec,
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
        SeriesSpec::Barbs {
            x,
            y,
            u,
            v,
            color,
            length_pt,
            linewidth,
            alpha,
            ..
        } => {
            tessellate_v3::tessellate_barbs(
                &mut sb.b2, x, y, u, v, *color, *length_pt, *linewidth, *alpha, mapper,
            );
        }
        SeriesSpec::TriColor {
            x,
            y,
            z,
            triangles,
            colormap,
            vmin,
            vmax,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            tessellate_v3::tessellate_tricolor(
                &mut sb.b2,
                sb.spec,
                x,
                y,
                z,
                triangles.as_deref(),
                colormap,
                *vmin,
                *vmax,
                *edgecolor,
                *edgewidth,
                *alpha,
                color_norm,
                mapper,
            )?;
        }
        SeriesSpec::TriContour {
            x,
            y,
            z,
            triangles,
            levels,
            filled,
            colormap,
            vmin,
            vmax,
            linewidth,
            alpha,
            ..
        } => {
            tessellate_v3::tessellate_tricontour(
                &mut sb.b2,
                sb.spec,
                x,
                y,
                z,
                triangles.as_deref(),
                levels,
                *filled,
                colormap,
                *vmin,
                *vmax,
                *linewidth,
                *alpha,
                color_norm,
                mapper,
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
    dash_pattern: Option<&[f64]>,
    dash_offset: Option<f64>,
    capstyle: Option<plotato_style::LineCap>,
    marker: MarkerShape,
    markersize: f64,
    markerfacecolor: Option<Color>,
    markeredgecolor: Option<Color>,
    markeredgewidth: Option<f64>,
    alpha: f32,
    step: StepMode,
    mapper: &DataMapper2D<'_>,
) {
    let n = x.len().min(y.len());
    if n == 0 {
        return;
    }
    let line_col = color_to_arr(color, alpha);

    let has_custom_dash = dash_pattern.is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));
    if (linestyle != LineStyle::None || has_custom_dash) && linewidth > 0.0 && line_col[3] > 0.0 {
        if sb.options.decimate_lines
            && step == StepMode::None
            && let Some(decimated) = decimate_line_minmax(x, y, mapper, sb.options.dpi)
        {
            if decimated.len() >= 2 {
                sb.b2.push_polyline_styled(
                    &decimated,
                    linewidth,
                    linestyle,
                    dash_pattern,
                    dash_offset,
                    capstyle,
                    line_col,
                );
            }
        } else if sb.options.decimate_lines && step == StepMode::None && n > 4000 {
            // Fast path for large non-monotonic polylines: cull off-screen segments and thin
            // consecutive sub-pixel points (< 0.45 pt) while preserving visual silhouette.
            let pb = mapper.plot_box;
            let pad = linewidth.max(2.0);
            let min_x = pb.x - pad;
            let max_x = pb.right() + pad;
            let min_y = pb.y - pad;
            let max_y = pb.bottom() + pad;
            let mut run: Vec<(f64, f64)> = Vec::new();
            let mut prev_pt: Option<(f64, f64)> = None;
            let mut prev_in = false;
            for i in 0..n {
                if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                    let cur_in = px >= min_x && px <= max_x && py >= min_y && py <= max_y;
                    if let Some((ax, ay)) = prev_pt {
                        let seg_visible = cur_in
                            || prev_in
                            || !(ax.max(px) < min_x
                                || ax.min(px) > max_x
                                || ay.max(py) < min_y
                                || ay.min(py) > max_y);
                        if seg_visible {
                            if run.is_empty() {
                                run.push((ax, ay));
                                run.push((px, py));
                            } else if let Some(&(lx, ly)) = run.last()
                                && ((px - lx).abs() + (py - ly).abs() >= 0.45 || !cur_in)
                            {
                                run.push((px, py));
                            }
                        } else if run.len() >= 2 {
                            sb.b2.push_polyline_styled(
                                &run,
                                linewidth,
                                linestyle,
                                dash_pattern,
                                dash_offset,
                                capstyle,
                                line_col,
                            );
                            run.clear();
                        } else {
                            run.clear();
                        }
                    } else if cur_in {
                        run.push((px, py));
                    }
                    prev_pt = Some((px, py));
                    prev_in = cur_in;
                } else {
                    if run.len() >= 2 {
                        sb.b2.push_polyline_styled(
                            &run,
                            linewidth,
                            linestyle,
                            dash_pattern,
                            dash_offset,
                            capstyle,
                            line_col,
                        );
                    }
                    run.clear();
                    prev_pt = None;
                    prev_in = false;
                }
            }
            if run.len() >= 2 {
                sb.b2.push_polyline_styled(
                    &run,
                    linewidth,
                    linestyle,
                    dash_pattern,
                    dash_offset,
                    capstyle,
                    line_col,
                );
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
                    sb.b2.push_polyline_styled(
                        &run,
                        linewidth,
                        linestyle,
                        dash_pattern,
                        dash_offset,
                        capstyle,
                        line_col,
                    );
                    run.clear();
                }
            }
            if !run.is_empty() {
                sb.b2.push_polyline_styled(
                    &run,
                    linewidth,
                    linestyle,
                    dash_pattern,
                    dash_offset,
                    capstyle,
                    line_col,
                );
            }
        }
    }

    if marker != MarkerShape::None && markersize > 0.0 {
        let m_fill = markerfacecolor.unwrap_or(color);
        let m_edge = markeredgecolor.filter(|ec| ec.a > 0.0);
        let m_ew = match (m_edge, markeredgewidth) {
            (Some(_), Some(w)) if w.is_finite() && w >= 0.0 => w,
            (Some(_), _) => sb.theme.patch_linewidth.max(0.8),
            (None, _) => 0.0,
        };
        if sb.options.instanced_markers
            && let Some(shape_id) = marker_shape_id(marker)
        {
            let inst_start = sb.marker_instances.len() as u32;
            let raw_fill = color_to_arr(m_fill, alpha);
            let edge = m_edge.map(|ec| color_to_arr(ec, alpha)).unwrap_or([0.0; 4]);
            let fill = if marker.is_stroke_only() && edge[3] > 0.0 {
                edge
            } else {
                raw_fill
            };
            let rad = (0.5 * markersize) as f32;
            for i in 0..n {
                if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                    sb.marker_instances.push(MarkerInstance {
                        cx: px as f32,
                        cy: py as f32,
                        radius: rad,
                        shape_id,
                        fill_color: fill,
                        edge_color: edge,
                        edge_width: m_ew as f32,
                    });
                }
            }
            let inst_end = sb.marker_instances.len() as u32;
            sb.push_marker_instances(Some(mapper.plot_box), inst_start, inst_end);
        } else {
            for i in 0..n {
                if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                    sb.b2
                        .push_marker(marker, px, py, markersize, m_fill, m_edge, m_ew, alpha);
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
        let cmap = resolve_cmap(sb.spec, colormap.unwrap_or(&theme.cmap_sequential));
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
        let explicit_ec = edgecolor
            .map(|ec| color_to_arr(ec, alpha))
            .filter(|arr| arr[3] > 0.0);
        let ec_arr = explicit_ec
            .filter(|_| edgewidth.is_finite() && edgewidth > 0.0)
            .unwrap_or([0.0; 4]);
        let ew = if ec_arr[3] > 0.0 {
            edgewidth as f32
        } else {
            0.0
        };
        let pb = mapper.plot_box;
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
            let rad = 0.5 * area.sqrt();
            if px + rad + edgewidth < pb.x
                || px - rad - edgewidth > pb.right()
                || py + rad + edgewidth < pb.y
                || py - rad - edgewidth > pb.bottom()
            {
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
            let raw_fill = color_to_arr(pt_col, alpha);
            let fill = if marker.is_stroke_only()
                && let Some(ec) = explicit_ec
            {
                ec
            } else {
                raw_fill
            };
            if fill[3] <= 0.0 && ec_arr[3] <= 0.0 {
                continue;
            }
            sb.marker_instances.push(MarkerInstance {
                cx: px as f32,
                cy: py as f32,
                radius: rad as f32,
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
    hatch: HatchPattern,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    let n = positions.len().min(heights.len());
    if n == 0 || !width.is_finite() || width == 0.0 {
        return;
    }
    let half_w = 0.5 * width.abs();
    let fill_col = color_to_arr(color, alpha);
    let edge_col = edgecolor.map(|ec| color_to_arr(ec, alpha));
    let hatch_col = tessellate_v3::resolve_hatch_color(color, edgecolor, theme, alpha);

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
        if !hatch.is_none() {
            tessellate_v3::push_hatch_rect(b2, rx, ry, rw, rh, hatch, hatch_col);
        }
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
    hatch: HatchPattern,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    let hist = compute_histogram(values, bins, range, density, cumulative);
    if hist.counts.is_empty() || hist.edges.len() != hist.counts.len() + 1 {
        return;
    }
    let fill_col = color_to_arr(color, alpha);
    let edge_col = edgecolor.map(|ec| color_to_arr(ec, alpha));
    let hatch_col = tessellate_v3::resolve_hatch_color(color, edgecolor, theme, alpha);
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
        if !hatch.is_none() {
            tessellate_v3::push_hatch_rect(b2, rx, ry, rw, rh, hatch, hatch_col);
        }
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
    hatch: HatchPattern,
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
    let hatch_col = tessellate_v3::resolve_hatch_color(color, Some(edgecolor), theme, alpha);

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

        if let (Some((x0, y0)), Some((x1, y1))) =
            (map_pv(pos, stats.min_whisker), map_pv(pos, stats.q1))
        {
            b2.push_line_segment(x0, y0, x1, y1, stroke_w, edge_col);
        }
        if let (Some((x0, y0)), Some((x1, y1))) =
            (map_pv(pos, stats.q3), map_pv(pos, stats.max_whisker))
        {
            b2.push_line_segment(x0, y0, x1, y1, stroke_w, edge_col);
        }
        for &wval in &[stats.min_whisker, stats.max_whisker] {
            if let (Some((x0, y0)), Some((x1, y1))) =
                (map_pv(pos - cw, wval), map_pv(pos + cw, wval))
            {
                b2.push_line_segment(x0, y0, x1, y1, stroke_w, edge_col);
            }
        }
        if let (Some((x0, y0)), Some((x1, y1))) =
            (map_pv(pos - hw, stats.q1), map_pv(pos + hw, stats.q3))
        {
            let rx = x0.min(x1);
            let ry = y0.min(y1);
            let rw = (x1 - x0).abs();
            let rh = (y1 - y0).abs();
            b2.push_rect(rx, ry, rw, rh, fill_col);
            if !hatch.is_none() {
                tessellate_v3::push_hatch_rect(b2, rx, ry, rw, rh, hatch, hatch_col);
            }
            b2.push_rect_outline(rx, ry, rw, rh, stroke_w, edge_col);
        }
        if let (Some((x0, y0)), Some((x1, y1))) = (
            map_pv(pos - hw, stats.median),
            map_pv(pos + hw, stats.median),
        ) {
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
    side: plotato_core::ViolinSide,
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
            let off_lo = match side {
                plotato_core::ViolinSide::High => 0.0,
                plotato_core::ViolinSide::Both | plotato_core::ViolinSide::Low => (d / max_d) * hw,
            };
            let off_hi = match side {
                plotato_core::ViolinSide::Low => 0.0,
                plotato_core::ViolinSide::Both | plotato_core::ViolinSide::High => (d / max_d) * hw,
            };
            if let (Some(lp), Some(rp)) = (map_pv(pos - off_lo, g), map_pv(pos + off_hi, g)) {
                left_pts.push(lp);
                right_pts.push(rp);
            }
        }
        if left_pts.len() >= 2 {
            for k in 0..(left_pts.len() - 1) {
                b2.push_quad(
                    left_pts[k],
                    right_pts[k],
                    right_pts[k + 1],
                    left_pts[k + 1],
                    fill_col,
                );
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
        let inner_hw = hw * 0.14;
        let (box_lo, box_hi, center_pos) = match side {
            plotato_core::ViolinSide::Both => (pos - inner_hw, pos + inner_hw, pos),
            plotato_core::ViolinSide::Low => (pos - inner_hw, pos, pos - 0.5 * inner_hw),
            plotato_core::ViolinSide::High => (pos, pos + inner_hw, pos + 0.5 * inner_hw),
        };
        if show_box {
            if let (Some((x0, y0)), Some((x1, y1))) = (
                map_pv(center_pos, bs.min_whisker),
                map_pv(center_pos, bs.max_whisker),
            ) {
                b2.push_line_segment(x0, y0, x1, y1, stroke_w, edge_col);
            }
            if let (Some((x0, y0)), Some((x1, y1))) = (map_pv(box_lo, bs.q1), map_pv(box_hi, bs.q3))
            {
                let (rx, ry, mut rw, mut rh) =
                    (x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs());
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
        if show_median && let Some((mx, my)) = map_pv(center_pos, bs.median) {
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
    hatch: HatchPattern,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    let n = x.len().min(y1.len()).min(y2.len());
    if n < 2 {
        return;
    }
    let fill_col = color_to_arr(color, alpha);
    let edge_col = edgecolor.map(|ec| color_to_arr(ec, alpha));
    let hatch_col = tessellate_v3::resolve_hatch_color(color, edgecolor, theme, alpha);

    let mut top_run: Vec<(f64, f64)> = Vec::new();
    let mut bot_run: Vec<(f64, f64)> = Vec::new();

    let flush = |b2: &mut MeshBuilder2D, top: &mut Vec<(f64, f64)>, bot: &mut Vec<(f64, f64)>| {
        if top.len() >= 2 {
            if fill_col[3] > 0.0 {
                for i in 0..(top.len() - 1) {
                    b2.push_quad(top[i], top[i + 1], bot[i + 1], bot[i], fill_col);
                }
            }
            if !hatch.is_none() {
                let mut poly = Vec::with_capacity(top.len() + bot.len());
                poly.extend_from_slice(top);
                poly.extend(bot.iter().rev().copied());
                tessellate_v3::push_hatch_polygon(b2, &poly, hatch, hatch_col);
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
        if let (Some(p1), Some(p2)) = (mapper.map_point(x[i], y1[i]), mapper.map_point(x[i], y2[i]))
        {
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
    xerr_low: Option<&[f64]>,
    yerr_low: Option<&[f64]>,
    color: Color,
    ecolor: Option<Color>,
    linewidth: f64,
    elinewidth: Option<f64>,
    capsize: f64,
    capthick: Option<f64>,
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
    let err_col = color_to_arr(ecolor.unwrap_or(color), alpha);
    let stem_lw = elinewidth
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or_else(|| linewidth.max(0.8));
    let cap_lw = capthick
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(stem_lw);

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

    if err_col[3] > 0.0 {
        for i in 0..n {
            let Some((px, py)) = mapper.map_point(x[i], y[i]) else {
                continue;
            };
            let x_up = xerr
                .and_then(|v| v.get(i).copied())
                .filter(|v| v.is_finite() && *v >= 0.0);
            let x_dn = match xerr_low {
                Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                None => x_up,
            };
            if (x_up.is_some() || x_dn.is_some())
                && let (Some((x_lo, _)), Some((x_hi, _))) = (
                    mapper.map_point(x[i] - x_dn.unwrap_or(0.0), y[i]),
                    mapper.map_point(x[i] + x_up.unwrap_or(0.0), y[i]),
                )
            {
                if stem_lw > 0.0 {
                    b2.push_line_segment(x_lo, py, x_hi, py, stem_lw, err_col);
                }
                if capsize > 0.0 && cap_lw > 0.0 {
                    if x_dn.is_some() {
                        b2.push_line_segment(
                            x_lo,
                            py - capsize,
                            x_lo,
                            py + capsize,
                            cap_lw,
                            err_col,
                        );
                    }
                    if x_up.is_some() {
                        b2.push_line_segment(
                            x_hi,
                            py - capsize,
                            x_hi,
                            py + capsize,
                            cap_lw,
                            err_col,
                        );
                    }
                }
            }
            let y_up = yerr
                .and_then(|v| v.get(i).copied())
                .filter(|v| v.is_finite() && *v >= 0.0);
            let y_dn = match yerr_low {
                Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                None => y_up,
            };
            if (y_up.is_some() || y_dn.is_some())
                && let (Some((_, y_lo)), Some((_, y_hi))) = (
                    mapper.map_point(x[i], y[i] - y_dn.unwrap_or(0.0)),
                    mapper.map_point(x[i], y[i] + y_up.unwrap_or(0.0)),
                )
            {
                if stem_lw > 0.0 {
                    b2.push_line_segment(px, y_lo, px, y_hi, stem_lw, err_col);
                }
                if capsize > 0.0 && cap_lw > 0.0 {
                    if y_dn.is_some() {
                        b2.push_line_segment(
                            px - capsize,
                            y_lo,
                            px + capsize,
                            y_lo,
                            cap_lw,
                            err_col,
                        );
                    }
                    if y_up.is_some() {
                        b2.push_line_segment(
                            px - capsize,
                            y_hi,
                            px + capsize,
                            y_hi,
                            cap_lw,
                            err_col,
                        );
                    }
                }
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
fn image_texture_fingerprint(
    data: &[f64],
    nrows: usize,
    ncols: usize,
    colormap: &str,
    cmap: &Colormap,
    vmin: Option<f64>,
    vmax: Option<f64>,
    color_norm: &ColorNorm,
    eff_alpha: f32,
    extra_salt: u64,
) -> u64 {
    let mut h = DefaultHasher::new();
    nrows.hash(&mut h);
    ncols.hash(&mut h);
    data.len().hash(&mut h);
    colormap.hash(&mut h);
    cmap.lut.hash(&mut h);
    vmin.map(f64::to_bits).hash(&mut h);
    vmax.map(f64::to_bits).hash(&mut h);
    format!("{color_norm:?}").hash(&mut h);
    eff_alpha.to_bits().hash(&mut h);
    extra_salt.hash(&mut h);
    for &v in data {
        v.to_bits().hash(&mut h);
    }
    h.finish()
}

fn geo_raster_metadata_salt(source_crs: Option<InputCrs>, affine: Option<[f64; 6]>) -> u64 {
    let mut h = DefaultHasher::new();
    match source_crs {
        None => 0u8.hash(&mut h),
        Some(crs) => {
            1u8.hash(&mut h);
            crs.hash_into(&mut h);
        }
    }
    match affine {
        None => 0u8.hash(&mut h),
        Some(gt) => {
            1u8.hash(&mut h);
            for v in gt {
                let bits = if v.is_nan() {
                    0x7ff8_0000_0000_0000
                } else if v == 0.0 {
                    0.0_f64.to_bits()
                } else {
                    v.to_bits()
                };
                bits.hash(&mut h);
            }
        }
    }
    h.finish()
}

fn build_colormapped_rgba(
    data: &[f64],
    nrows: usize,
    ncols: usize,
    tex_w: u32,
    tex_h: u32,
    cmap: &Colormap,
    vmin: Option<f64>,
    vmax: Option<f64>,
    color_norm: &ColorNorm,
    eff_alpha: f32,
) -> Vec<u8> {
    let (lo, hi) = resolve_vmin_vmax(data, vmin, vmax);
    let tw = tex_w as usize;
    let th = tex_h as usize;
    let mut rgba = vec![0u8; tw * th * 4];
    for r in 0..th {
        let src_r = if th == nrows {
            r
        } else {
            ((r * nrows) / th).min(nrows - 1)
        };
        let row_base = src_r * ncols;
        let out_row = r * tw * 4;
        for c in 0..tw {
            let src_c = if tw == ncols {
                c
            } else {
                ((c * ncols) / tw).min(ncols - 1)
            };
            let val = data[row_base + src_c];
            if val.is_finite() {
                let col = cmap.sample(color_norm.normalize(val, lo, hi));
                let a = (col.a * eff_alpha).clamp(0.0, 1.0);
                let idx = out_row + c * 4;
                rgba[idx] = (col.r.clamp(0.0, 1.0) * 255.0).round() as u8;
                rgba[idx + 1] = (col.g.clamp(0.0, 1.0) * 255.0).round() as u8;
                rgba[idx + 2] = (col.b.clamp(0.0, 1.0) * 255.0).round() as u8;
                rgba[idx + 3] = (a * 255.0).round() as u8;
            }
        }
    }
    rgba
}

#[allow(clippy::too_many_arguments)]
fn emit_external_png_overlay(
    sb: &mut SceneBuilder<'_>,
    png_base64: &str,
    target_rect: Rect,
    alpha: f32,
) {
    if png_base64.is_empty() || target_rect.width <= 0.0 || target_rect.height <= 0.0 {
        return;
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return;
    }
    let mut h = DefaultHasher::new();
    "ext-png-v1".hash(&mut h);
    png_base64.len().hash(&mut h);
    png_base64.as_bytes().hash(&mut h);
    eff_alpha.to_bits().hash(&mut h);
    let key = h.finish();

    let Some(png_bytes) = decode_base64_std(png_base64) else {
        return;
    };
    let mut decoder = png::Decoder::new(std::io::Cursor::new(png_bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let Ok(mut reader) = decoder.read_info() else {
        return;
    };
    let Some(buf_size) = reader.output_buffer_size() else {
        return;
    };
    let mut raw = vec![0u8; buf_size];
    let Ok(info) = reader.next_frame(&mut raw) else {
        return;
    };
    let width = info.width;
    let height = info.height;
    if width == 0 || height == 0 {
        return;
    }
    let is_cached = GpuContext::shared()
        .map(|ctx| ctx.has_cached_image(key, width, height))
        .unwrap_or(false);
    let rgba_pixels = if is_cached {
        None
    } else {
        let pixels = &raw[..info.buffer_size()];
        let npix = (width as usize).saturating_mul(height as usize);
        let mut rgba = vec![0u8; npix * 4];
        match info.color_type {
            png::ColorType::Rgba => {
                rgba.copy_from_slice(&pixels[..npix * 4]);
            }
            png::ColorType::Rgb => {
                for i in 0..npix {
                    rgba[i * 4] = pixels[i * 3];
                    rgba[i * 4 + 1] = pixels[i * 3 + 1];
                    rgba[i * 4 + 2] = pixels[i * 3 + 2];
                    rgba[i * 4 + 3] = 255;
                }
            }
            png::ColorType::GrayscaleAlpha => {
                for i in 0..npix {
                    let g = pixels[i * 2];
                    rgba[i * 4] = g;
                    rgba[i * 4 + 1] = g;
                    rgba[i * 4 + 2] = g;
                    rgba[i * 4 + 3] = pixels[i * 2 + 1];
                }
            }
            png::ColorType::Grayscale => {
                for i in 0..npix {
                    let g = pixels[i];
                    rgba[i * 4] = g;
                    rgba[i * 4 + 1] = g;
                    rgba[i * 4 + 2] = g;
                    rgba[i * 4 + 3] = 255;
                }
            }
            _ => return,
        }
        if eff_alpha < 0.9999 {
            for px in rgba.chunks_exact_mut(4) {
                px[3] = ((px[3] as f32) * eff_alpha).round().clamp(0.0, 255.0) as u8;
            }
        }
        Some(Arc::new(rgba))
    };

    sb.push_image(DrawBatchImage {
        scissor: Some(target_rect),
        data_axes_id: None,
        rect_pt: target_rect,
        uv_rect: [0.0, 0.0, 1.0, 1.0],
        nearest: false,
        texture_key: key,
        width,
        height,
        rgba_pixels,
    });
}

fn decode_base64_std(input: &str) -> Option<Vec<u8>> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity((bytes.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u8;
    for &b in bytes {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => return None,
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
}

#[allow(clippy::too_many_arguments)]
fn emit_gpu_image_quad(
    sb: &mut SceneBuilder<'_>,
    data: &[f64],
    nrows: usize,
    ncols: usize,
    rx: f64,
    ry: f64,
    rw: f64,
    rh: f64,
    flip_x: bool,
    flip_y: bool,
    nearest: bool,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    color_norm: &ColorNorm,
    eff_alpha: f32,
    extra_salt: u64,
    plot_box: Rect,
) -> Result<(), WgpuError> {
    let max_tex_dim = GpuContext::shared()
        .map(|ctx| ctx.device.limits().max_texture_dimension_2d as usize)
        .unwrap_or(4096)
        .min(4096);
    let tex_w = ncols.min(max_tex_dim).max(1) as u32;
    let tex_h = nrows.min(max_tex_dim).max(1) as u32;
    let cmap = resolve_cmap(sb.spec, colormap);
    let key = image_texture_fingerprint(
        data, nrows, ncols, colormap, &cmap, vmin, vmax, color_norm, eff_alpha, extra_salt,
    );
    let is_cached = GpuContext::shared()
        .map(|ctx| ctx.has_cached_image(key, tex_w, tex_h))
        .unwrap_or(false);
    let rgba_pixels = if is_cached {
        None
    } else {
        Some(Arc::new(build_colormapped_rgba(
            data, nrows, ncols, tex_w, tex_h, &cmap, vmin, vmax, color_norm, eff_alpha,
        )))
    };
    let (u0, u1) = if flip_x {
        (1.0_f32, 0.0_f32)
    } else {
        (0.0_f32, 1.0_f32)
    };
    let (v0, v1) = if flip_y {
        (1.0_f32, 0.0_f32)
    } else {
        (0.0_f32, 1.0_f32)
    };
    sb.push_image(DrawBatchImage {
        scissor: Some(plot_box),
        data_axes_id: None,
        rect_pt: Rect::new(rx, ry, rw, rh),
        uv_rect: [u0, v0, u1, v1],
        nearest,
        texture_key: key,
        width: tex_w,
        height: tex_h,
        rgba_pixels,
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn tessellate_image(
    sb: &mut SceneBuilder<'_>,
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
    let pb = mapper.plot_box;
    if rx + rw < pb.x || rx > pb.right() || ry + rh < pb.y || ry > pb.bottom() {
        return Ok(());
    }

    let flip_x = cx0 > cx1;
    let flip_y = origin_lower ^ (cy0 < cy1);
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }

    emit_gpu_image_quad(
        sb,
        data,
        nrows,
        ncols,
        rx,
        ry,
        rw,
        rh,
        flip_x,
        flip_y,
        matches!(interpolation, Interpolation::Nearest),
        colormap,
        vmin,
        vmax,
        color_norm,
        eff_alpha,
        0,
        pb,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_geo_raster(
    sb: &mut SceneBuilder<'_>,
    values: &[f64],
    src_rgba: Option<&[u8]>,
    nrows: usize,
    ncols: usize,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    color_norm: &ColorNorm,
    interpolation: Interpolation,
    alpha: f32,
    source_crs: Option<InputCrs>,
    affine: Option<[f64; 6]>,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    if nrows == 0 || ncols == 0 {
        return Ok(());
    }
    let Some((cx0, cy0)) = mapper.map_point(x_bounds.0, y_bounds.0) else {
        return Ok(());
    };
    let Some((cx1, cy1)) = mapper.map_point(x_bounds.1, y_bounds.1) else {
        return Ok(());
    };
    let rx = cx0.min(cx1);
    let ry = cy0.min(cy1);
    let rw = (cx1 - cx0).abs();
    let rh = (cy1 - cy0).abs();
    if rw <= 0.0 || rh <= 0.0 {
        return Ok(());
    }
    let pb = mapper.plot_box;
    if rx + rw < pb.x || rx > pb.right() || ry + rh < pb.y || ry > pb.bottom() {
        return Ok(());
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }

    let flip_x = cx0 > cx1;
    // GeoRaster row 0 is at y_bounds.1 (top / origin_lower = false).
    let flip_y = cy0 < cy1;
    let nearest = matches!(interpolation, Interpolation::Nearest);
    let meta_salt = geo_raster_metadata_salt(source_crs, affine);

    if let Some(buf) = src_rgba {
        if buf.len() != nrows * ncols * 4 {
            return Ok(());
        }
        let max_tex_dim = GpuContext::shared()
            .map(|ctx| ctx.device.limits().max_texture_dimension_2d as usize)
            .unwrap_or(4096)
            .min(4096);
        let tex_w = ncols.min(max_tex_dim).max(1) as u32;
        let tex_h = nrows.min(max_tex_dim).max(1) as u32;

        let mut h = DefaultHasher::new();
        "geo-rgba-v2".hash(&mut h);
        nrows.hash(&mut h);
        ncols.hash(&mut h);
        eff_alpha.to_bits().hash(&mut h);
        meta_salt.hash(&mut h);
        buf.hash(&mut h);
        let key = h.finish();
        let is_cached = GpuContext::shared()
            .map(|ctx| ctx.has_cached_image(key, tex_w, tex_h))
            .unwrap_or(false);
        let rgba_pixels = if is_cached {
            None
        } else {
            let tw = tex_w as usize;
            let th = tex_h as usize;
            let mut out = vec![0u8; tw * th * 4];
            for r in 0..th {
                let src_r = if th == nrows {
                    r
                } else {
                    ((r * nrows) / th).min(nrows - 1)
                };
                for c in 0..tw {
                    let src_c = if tw == ncols {
                        c
                    } else {
                        ((c * ncols) / tw).min(ncols - 1)
                    };
                    let in_idx = (src_r * ncols + src_c) * 4;
                    let out_idx = (r * tw + c) * 4;
                    out[out_idx] = buf[in_idx];
                    out[out_idx + 1] = buf[in_idx + 1];
                    out[out_idx + 2] = buf[in_idx + 2];
                    out[out_idx + 3] = ((buf[in_idx + 3] as f32) * eff_alpha).round() as u8;
                }
            }
            Some(Arc::new(out))
        };
        let (u0, u1) = if flip_x {
            (1.0_f32, 0.0_f32)
        } else {
            (0.0_f32, 1.0_f32)
        };
        let (v0, v1) = if flip_y {
            (1.0_f32, 0.0_f32)
        } else {
            (0.0_f32, 1.0_f32)
        };
        sb.push_image(DrawBatchImage {
            scissor: Some(pb),
            data_axes_id: None,
            rect_pt: Rect::new(rx, ry, rw, rh),
            uv_rect: [u0, v0, u1, v1],
            nearest,
            texture_key: key,
            width: tex_w,
            height: tex_h,
            rgba_pixels,
        });
        return Ok(());
    }

    if nrows.checked_mul(ncols) != Some(values.len()) {
        return Ok(());
    }
    emit_gpu_image_quad(
        sb, values, nrows, ncols, rx, ry, rw, rh, flip_x, flip_y, nearest, colormap, vmin, vmax,
        color_norm, eff_alpha, meta_salt, pb,
    )
}

fn is_uniform_monotonic_edges(edges: &[f64]) -> bool {
    if edges.len() < 2 {
        return false;
    }
    let first = edges[0];
    let last = edges[edges.len() - 1];
    if !first.is_finite() || !last.is_finite() {
        return false;
    }
    let total = last - first;
    if total.abs() <= 1e-12 {
        return false;
    }
    let step = total / (edges.len() - 1) as f64;
    let tol = step.abs() * 1e-3 + 1e-9;
    for (i, &v) in edges.iter().enumerate() {
        let expected = first + (i as f64) * step;
        if !v.is_finite() || (v - expected).abs() > tol {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn tessellate_quadmesh(
    sb: &mut SceneBuilder<'_>,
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
    edgecolor: Option<Color>,
    linewidth: Option<f64>,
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
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }
    let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.5);
    let active_ec = edgecolor.filter(|c| c.a > 0.0 && eff_lw > 0.0);

    // GPU textured-quad fast path for regular linear grids (99% of pcolormesh calls):
    // renders 1000x1000+ grids as 2 triangles with cached RGBA8 GPU texture (~1 ms/frame).
    // `sb.push_image` flushes prior 2D geometry and preserves sequential batch order, so
    // optional cell edges pushed to `sb.b2` right afterward always render strictly on top
    // of the textured quad for ANY grid size (including > 10,000 cells).
    if matches!(mapper.xscale, ScaleKind::Linear)
        && matches!(mapper.yscale, ScaleKind::Linear)
        && is_uniform_monotonic_edges(x_edges)
        && is_uniform_monotonic_edges(y_edges)
        && let (Some((cx0, cy0)), Some((cx1, cy1))) = (
            mapper.map_point(x_edges[0], y_edges[0]),
            mapper.map_point(x_edges[ncols], y_edges[nrows]),
        )
    {
        let rx = cx0.min(cx1);
        let ry = cy0.min(cy1);
        let rw = (cx1 - cx0).abs();
        let rh = (cy1 - cy0).abs();
        let pb = mapper.plot_box;
        if rw > 0.0
            && rh > 0.0
            && rx + rw >= pb.x
            && rx <= pb.right()
            && ry + rh >= pb.y
            && ry <= pb.bottom()
        {
            let flip_x = cx0 > cx1;
            let flip_y = cy0 > cy1;
            emit_gpu_image_quad(
                sb, z, nrows, ncols, rx, ry, rw, rh, flip_x, flip_y, true, colormap, vmin, vmax,
                color_norm, eff_alpha, 0, pb,
            )?;
            if let Some(ec) = active_ec {
                let edge_col = color_to_arr(ec, eff_alpha);
                let xs: Vec<f64> = x_edges.iter().map(|&x| mapper.map_x(x)).collect();
                let ys: Vec<f64> = y_edges.iter().map(|&y| mapper.map_y(y)).collect();
                let b2 = &mut sb.b2;
                if z.iter().all(|v| v.is_finite()) {
                    // O(nrows + ncols) crisp grid lines covering all cells cleanly.
                    for &y in &ys {
                        if y.is_finite() && y >= pb.y - eff_lw && y <= pb.bottom() + eff_lw {
                            b2.push_line_segment(rx, y, rx + rw, y, eff_lw, edge_col);
                        }
                    }
                    for &x in &xs {
                        if x.is_finite() && x >= pb.x - eff_lw && x <= pb.right() + eff_lw {
                            b2.push_line_segment(x, ry, x, ry + rh, eff_lw, edge_col);
                        }
                    }
                } else {
                    for r in 0..nrows {
                        let (cy0, cy1) = (ys[r], ys[r + 1]);
                        if !cy0.is_finite() || !cy1.is_finite() {
                            continue;
                        }
                        let cell_y = cy0.min(cy1);
                        let cell_h = (cy1 - cy0).abs();
                        if cell_h <= 0.0 || cell_y + cell_h < pb.y || cell_y > pb.bottom() {
                            continue;
                        }
                        for c in 0..ncols {
                            if !z[r * ncols + c].is_finite() {
                                continue;
                            }
                            let (cx0, cx1) = (xs[c], xs[c + 1]);
                            if !cx0.is_finite() || !cx1.is_finite() {
                                continue;
                            }
                            let cell_x = cx0.min(cx1);
                            let cell_w = (cx1 - cx0).abs();
                            if cell_w <= 0.0 || cell_x + cell_w < pb.x || cell_x > pb.right() {
                                continue;
                            }
                            b2.push_line_segment(
                                cell_x,
                                cell_y,
                                cell_x + cell_w,
                                cell_y,
                                eff_lw,
                                edge_col,
                            );
                            b2.push_line_segment(
                                cell_x + cell_w,
                                cell_y,
                                cell_x + cell_w,
                                cell_y + cell_h,
                                eff_lw,
                                edge_col,
                            );
                            b2.push_line_segment(
                                cell_x + cell_w,
                                cell_y + cell_h,
                                cell_x,
                                cell_y + cell_h,
                                eff_lw,
                                edge_col,
                            );
                            b2.push_line_segment(
                                cell_x,
                                cell_y + cell_h,
                                cell_x,
                                cell_y,
                                eff_lw,
                                edge_col,
                            );
                        }
                    }
                }
            }
        }
        return Ok(());
    }

    let cmap = resolve_cmap(sb.spec, colormap);
    let b2 = &mut sb.b2;
    let (lo, hi) = resolve_vmin_vmax(z, vmin, vmax);

    // Precompute mapped edge coordinates once (O(nrows + ncols) instead of O(nrows * ncols)),
    // cull to visible rows/cols, and stride oversized grids to screen resolution.
    let xs: Vec<f64> = x_edges.iter().map(|&x| mapper.map_x(x)).collect();
    let ys: Vec<f64> = y_edges.iter().map(|&y| mapper.map_y(y)).collect();
    let pb = mapper.plot_box;

    let mut vis_rows: Vec<usize> = Vec::new();
    for r in 0..nrows {
        let (cy0, cy1) = (ys[r], ys[r + 1]);
        if cy0.is_finite() && cy1.is_finite() {
            let ry = cy0.min(cy1);
            let rh = (cy1 - cy0).abs();
            if ry + rh >= pb.y && ry <= pb.bottom() {
                vis_rows.push(r);
            }
        }
    }
    let mut vis_cols: Vec<usize> = Vec::new();
    for c in 0..ncols {
        let (cx0, cx1) = (xs[c], xs[c + 1]);
        if cx0.is_finite() && cx1.is_finite() {
            let rx = cx0.min(cx1);
            let rw = (cx1 - cx0).abs();
            if rx + rw >= pb.x && rx <= pb.right() {
                vis_cols.push(c);
            }
        }
    }
    if vis_rows.is_empty() || vis_cols.is_empty() {
        return Ok(());
    }

    let max_cols = ((pb.width * 2.0).ceil() as usize).clamp(64, 384);
    let max_rows = ((pb.height * 2.0).ceil() as usize).clamp(64, 384);
    let step_r = (vis_rows.len() / max_rows).max(1);
    let step_c = (vis_cols.len() / max_cols).max(1);

    let mut ri = 0usize;
    while ri < vis_rows.len() {
        let ri_next = (ri + step_r).min(vis_rows.len());
        let r0 = vis_rows[ri];
        let r1 = vis_rows[ri_next - 1] + 1;
        let r_mid = vis_rows[ri + (ri_next - ri) / 2];
        let (cy0, cy1) = (ys[r0], ys[r1]);
        if cy0.is_finite() && cy1.is_finite() {
            let ry = cy0.min(cy1);
            let rh = (cy1 - cy0).abs();
            let mut ci = 0usize;
            while ci < vis_cols.len() {
                let ci_next = (ci + step_c).min(vis_cols.len());
                let c0 = vis_cols[ci];
                let c1 = vis_cols[ci_next - 1] + 1;
                let c_mid = vis_cols[ci + (ci_next - ci) / 2];
                let (cx0, cx1) = (xs[c0], xs[c1]);
                if cx0.is_finite() && cx1.is_finite() {
                    let rx = cx0.min(cx1);
                    let rw = (cx1 - cx0).abs();
                    let val = z[r_mid * ncols + c_mid];
                    if val.is_finite() {
                        let col = cmap.sample(color_norm.normalize(val, lo, hi));
                        b2.push_rect(rx, ry, rw, rh, color_to_arr(col, eff_alpha));
                    }
                }
                ci = ci_next;
            }
        }
        ri = ri_next;
    }

    if let Some(ec) = active_ec {
        let edge_col = color_to_arr(ec, eff_alpha);
        let mut ri = 0usize;
        while ri < vis_rows.len() {
            let ri_next = (ri + step_r).min(vis_rows.len());
            let r0 = vis_rows[ri];
            let r1 = vis_rows[ri_next - 1] + 1;
            let r_mid = vis_rows[ri + (ri_next - ri) / 2];
            let (cy0, cy1) = (ys[r0], ys[r1]);
            if cy0.is_finite() && cy1.is_finite() {
                let ry = cy0.min(cy1);
                let rh = (cy1 - cy0).abs();
                let mut ci = 0usize;
                while ci < vis_cols.len() {
                    let ci_next = (ci + step_c).min(vis_cols.len());
                    let c0 = vis_cols[ci];
                    let c1 = vis_cols[ci_next - 1] + 1;
                    let c_mid = vis_cols[ci + (ci_next - ci) / 2];
                    let (cx0, cx1) = (xs[c0], xs[c1]);
                    if cx0.is_finite() && cx1.is_finite() {
                        let rx = cx0.min(cx1);
                        let rw = (cx1 - cx0).abs();
                        let val = z[r_mid * ncols + c_mid];
                        if val.is_finite() && rw > 0.0 && rh > 0.0 {
                            b2.push_line_segment(rx, ry, rx + rw, ry, eff_lw, edge_col);
                            b2.push_line_segment(rx + rw, ry, rx + rw, ry + rh, eff_lw, edge_col);
                            b2.push_line_segment(rx + rw, ry + rh, rx, ry + rh, eff_lw, edge_col);
                            b2.push_line_segment(rx, ry + rh, rx, ry, eff_lw, edge_col);
                        }
                    }
                    ci = ci_next;
                }
            }
            ri = ri_next;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn tessellate_contour(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    levels: &[f64],
    filled: bool,
    extend: ColorbarExtend,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    color_norm: &ColorNorm,
    linewidth: f64,
    linestyles: Option<&[LineStyle]>,
    alpha: f32,
    fast_lod: bool,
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

    let cmap = resolve_cmap(spec, colormap);
    let (zmin, zmax) = resolve_vmin_vmax(z, None, None);

    let mut resolved_levels: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved_levels.sort_by(|a, b| a.total_cmp(b));
    resolved_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);

    if resolved_levels.is_empty() || (filled && resolved_levels.len() < 2) {
        let nice: Vec<f64> = plotato_core::compute_ticks(zmin, zmax, &ScaleKind::Linear, 9)
            .major
            .into_iter()
            .map(|t| t.value)
            .filter(|v| v.is_finite())
            .collect();
        if nice.len() >= 2 {
            resolved_levels = nice;
        } else {
            let n_auto = 8usize;
            let span = if (zmax - zmin).abs() < 1e-15 {
                1.0
            } else {
                zmax - zmin
            };
            resolved_levels = (0..=n_auto)
                .map(|i| zmin + span * (i as f64 / n_auto as f64))
                .collect();
        }
    }

    let default_vmin = resolved_levels.first().copied().unwrap_or(zmin);
    let default_vmax = resolved_levels.last().copied().unwrap_or(zmax);
    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

    let pb = mapper.plot_box;
    let max_contour_dim = if fast_lod { 120usize } else { 220usize };
    let step_r = (nrows / max_contour_dim).max(1);
    let step_c = (ncols / max_contour_dim).max(1);
    let mut row_idx: Vec<usize> = (0..nrows).step_by(step_r).collect();
    if *row_idx.last().unwrap_or(&0) != nrows - 1 {
        row_idx.push(nrows - 1);
    }
    let mut col_idx: Vec<usize> = (0..ncols).step_by(step_c).collect();
    if *col_idx.last().unwrap_or(&0) != ncols - 1 {
        col_idx.push(ncols - 1);
    }

    if filled {
        let n_bands = resolved_levels.len().saturating_sub(1);
        if n_bands == 0 {
            return Ok(());
        }
        let first_level = resolved_levels[0];
        let last_level = resolved_levels[n_bands];
        let span_pad = (zmax - zmin)
            .abs()
            .max((last_level - first_level).abs())
            .max(1.0)
            * 1e3
            + 1e6;
        let extend_min = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
        let extend_max = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
        let lo_sentinel = zmin.min(first_level) - span_pad;
        let hi_sentinel = zmax.max(last_level) + span_pad;
        let under_col = color_to_arr(cmap.sample(0.0), alpha);
        let over_col = color_to_arr(cmap.sample(1.0), alpha);
        let has_under = extend_min && zmin < first_level && under_col[3] > 0.0;
        let has_over = extend_max && zmax > last_level && over_col[3] > 0.0;

        let band_colors: Vec<[f32; 4]> = (0..n_bands)
            .map(|b| {
                let mid = 0.5 * (resolved_levels[b] + resolved_levels[b + 1]);
                color_to_arr(cmap.sample(color_norm.normalize(mid, lo, hi)), alpha)
            })
            .collect();

        // Pre-map strided grid points once so inner band-clipping does zero map_point calls
        // and rejects off-screen cells immediately.
        let sr = row_idx.len();
        let sc = col_idx.len();
        let mut mapped_grid: Vec<Option<([f64; 2], f64)>> = Vec::with_capacity(sr * sc);
        for &r in &row_idx {
            for &c in &col_idx {
                let idx = r * ncols + c;
                let v = z[idx];
                let (xv, yv) = if is_1d {
                    (x[c], y[r])
                } else {
                    (x[idx], y[idx])
                };
                if v.is_finite()
                    && let Some((mx, my)) = mapper.map_point(xv, yv)
                {
                    mapped_grid.push(Some(([mx, my], v)));
                } else {
                    mapped_grid.push(None);
                }
            }
        }

        let mut poly_pts = [(0.0_f64, 0.0_f64); 8];
        for r in 0..(sr - 1) {
            for c in 0..(sc - 1) {
                let (Some((p0, v0)), Some((p1, v1)), Some((p2, v2)), Some((p3, v3))) = (
                    mapped_grid[r * sc + c],
                    mapped_grid[r * sc + (c + 1)],
                    mapped_grid[(r + 1) * sc + (c + 1)],
                    mapped_grid[(r + 1) * sc + c],
                ) else {
                    continue;
                };
                // Viewport cull entire cell
                let cmin_x = p0[0].min(p1[0]).min(p2[0]).min(p3[0]);
                let cmax_x = p0[0].max(p1[0]).max(p2[0]).max(p3[0]);
                let cmin_y = p0[1].min(p1[1]).min(p2[1]).min(p3[1]);
                let cmax_y = p0[1].max(p1[1]).max(p2[1]).max(p3[1]);
                if cmax_x < pb.x || cmin_x > pb.right() || cmax_y < pb.y || cmin_y > pb.bottom() {
                    continue;
                }
                let tris = [
                    [(p0, v0), (p1, v1), (p2, v2)],
                    [(p0, v0), (p2, v2), (p3, v3)],
                ];
                for tri in &tris {
                    let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                    let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                    if has_under && tmin < first_level {
                        let count =
                            clip_tri_to_band_stack(tri, lo_sentinel, first_level, &mut poly_pts);
                        if count >= 3 {
                            b2.push_convex_poly(&poly_pts[..count], under_col);
                        }
                    }
                    for (b, &col) in band_colors.iter().enumerate() {
                        if col[3] <= 0.0 {
                            continue;
                        }
                        let blo = resolved_levels[b];
                        let bhi = resolved_levels[b + 1];
                        if tmax < blo || tmin > bhi {
                            continue;
                        }
                        let count = clip_tri_to_band_stack(tri, blo, bhi, &mut poly_pts);
                        if count >= 3 {
                            b2.push_convex_poly(&poly_pts[..count], col);
                        }
                    }
                    if has_over && tmax > last_level {
                        let count =
                            clip_tri_to_band_stack(tri, last_level, hi_sentinel, &mut poly_pts);
                        if count >= 3 {
                            b2.push_convex_poly(&poly_pts[..count], over_col);
                        }
                    }
                }
            }
        }
    } else {
        let contour_levels = if step_r == 1 && step_c == 1 {
            compute_contours(x, y, z, nrows, ncols, &resolved_levels)
        } else {
            let sr = row_idx.len();
            let sc = col_idx.len();
            let mut sz = Vec::with_capacity(sr * sc);
            let (sx, sy) = if is_1d {
                let sx: Vec<f64> = col_idx.iter().map(|&c| x[c]).collect();
                let sy: Vec<f64> = row_idx.iter().map(|&r| y[r]).collect();
                for &r in &row_idx {
                    for &c in &col_idx {
                        sz.push(z[r * ncols + c]);
                    }
                }
                (sx, sy)
            } else {
                let mut sx = Vec::with_capacity(sr * sc);
                let mut sy = Vec::with_capacity(sr * sc);
                for &r in &row_idx {
                    for &c in &col_idx {
                        let idx = r * ncols + c;
                        sx.push(x[idx]);
                        sy.push(y[idx]);
                        sz.push(z[idx]);
                    }
                }
                (sx, sy)
            };
            compute_contours(&sx, &sy, &sz, sr, sc, &resolved_levels)
        };
        let lw = linewidth.max(0.5);
        let neg_dashed = colormap.starts_with("__mono_dash_");
        let custom_ls = linestyles.filter(|v| !v.is_empty());
        let mut run = Vec::new();
        for (level_idx, cl) in contour_levels.into_iter().enumerate() {
            let ls = if let Some(lss) = custom_ls {
                lss[level_idx % lss.len()]
            } else if neg_dashed && cl.level < 0.0 {
                LineStyle::Dashed
            } else {
                LineStyle::Solid
            };
            if ls == LineStyle::None {
                continue;
            }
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
                        b2.push_polyline(&run, lw, ls, col);
                        run.clear();
                    } else {
                        run.clear();
                    }
                }
                if run.len() >= 2 {
                    b2.push_polyline(&run, lw, ls, col);
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn clip_tri_to_band_stack(
    tri: &[([f64; 2], f64); 3],
    blo: f64,
    bhi: f64,
    out: &mut [(f64, f64); 8],
) -> usize {
    let mut tmp1 = [([0.0; 2], 0.0); 8];
    let n1 = clip_poly_halfplane_stack(tri, blo, true, &mut tmp1);
    if n1 < 3 {
        return 0;
    }
    let mut tmp2 = [([0.0; 2], 0.0); 8];
    let n2 = clip_poly_halfplane_stack(&tmp1[..n1], bhi, false, &mut tmp2);
    if n2 < 3 {
        return 0;
    }
    for i in 0..n2 {
        out[i] = (tmp2[i].0[0], tmp2[i].0[1]);
    }
    n2
}

fn clip_poly_halfplane_stack(
    poly: &[([f64; 2], f64)],
    thresh: f64,
    keep_ge: bool,
    out: &mut [([f64; 2], f64); 8],
) -> usize {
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

    if poly.is_empty() {
        return 0;
    }
    let mut count = 0usize;
    let mut prev = poly[poly.len() - 1];
    let mut prev_in = inside(prev.1);
    for &curr in poly {
        let curr_in = inside(curr.1);
        if curr_in {
            if !prev_in && count < out.len() {
                out[count] = intersect(prev, curr);
                count += 1;
            }
            if count < out.len() {
                out[count] = curr;
                count += 1;
            }
        } else if prev_in && count < out.len() {
            out[count] = intersect(prev, curr);
            count += 1;
        }
        prev = curr;
        prev_in = curr_in;
    }
    count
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

    let target_max_pt = (mapper.plot_box.width.min(mapper.plot_box.height)
        / ((n as f64).sqrt().max(2.0) * 0.90))
        .clamp(14.0, 34.0);
    let sx_dir = if mapper.invert_x { -1.0 } else { 1.0 };
    let sy_dir = if mapper.invert_y { 1.0 } else { -1.0 };
    let lw = if linewidth.is_finite() {
        (linewidth * 0.72).clamp(0.55, 2.2)
    } else {
        0.75
    };
    let eff_hl = if head_length.is_finite() {
        (head_length * 1.12).clamp(2.5, 8.0)
    } else {
        4.5
    };
    let eff_hw = if head_width.is_finite() {
        (head_width * 0.95).clamp(1.8, 6.0)
    } else {
        2.8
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
    let fast_lod = !sb.options.msaa;
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    sb.begin_2d(Some(pb));
    sb.b2
        .push_rect(pb.x, pb.y, pb.width, pb.height, color_to_arr(bg, 1.0));
    sb.flush_2d();

    let spec = sb.spec;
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
                    spec,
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
                    fast_lod,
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
                    spec,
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
                tessellate_surface_wireframe_3d(
                    b3, &mapper, x, y, z, *nrows, *ncols, *alpha, eye_dir,
                );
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
        axes_id: ax.id,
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
                b2.push_line_segment(
                    p[0],
                    p[1],
                    p[0] + ox * tick_len,
                    p[1] + oy * tick_len,
                    tick_lw,
                    tick_col,
                );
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
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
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
                b2.push_line_segment(
                    p[0],
                    p[1],
                    p[0] + ox * tick_len,
                    p[1] + oy * tick_len,
                    tick_lw,
                    tick_col,
                );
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
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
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
        let align = if ox > 0.0 {
            TextAlign::Left
        } else {
            TextAlign::Right
        };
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
                    border_color: None,
                    border_width_pt: 0.0,
                    bbox: None,
                    linespacing: None,
                    italic: false,
                });
            }
        }
        if let Some(zlabel) = ax
            .config
            .zlabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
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
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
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
    if len < 1e-6 {
        (0.0, 1.0)
    } else {
        (dx / len, dy / len)
    }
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
    spec: &FigureSpec,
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
    fast_lod: bool,
) -> Result<(), WgpuError> {
    if nrows < 2 || ncols < 2 || nrows.checked_mul(ncols) != Some(z.len()) {
        return Ok(());
    }
    let is_1d = x.len() == ncols && y.len() == nrows;
    let is_2d = x.len() == z.len() && y.len() == z.len();
    if !is_1d && !is_2d {
        return Ok(());
    }
    let cmap = resolve_cmap(spec, colormap);
    let (lo, hi) = resolve_vmin_vmax(z, vmin, vmax);

    // Cap surface tessellation resolution (120 per axis in interactive fast mode,
    // 256 in quality mode) so 1000x1000 grids orbit smoothly at 120+ FPS.
    let max_surf_dim = if fast_lod { 120usize } else { 256usize };
    let step_r = (nrows / max_surf_dim).max(1);
    let step_c = (ncols / max_surf_dim).max(1);
    let mut row_idx: Vec<usize> = (0..nrows).step_by(step_r).collect();
    if *row_idx.last().unwrap_or(&0) != nrows - 1 {
        row_idx.push(nrows - 1);
    }
    let mut col_idx: Vec<usize> = (0..ncols).step_by(step_c).collect();
    if *col_idx.last().unwrap_or(&0) != ncols - 1 {
        col_idx.push(ncols - 1);
    }
    let sr = row_idx.len();
    let sc = col_idx.len();

    let mut positions: Vec<Option<Vec3>> = Vec::with_capacity(sr * sc);
    let mut colors: Vec<[f32; 4]> = Vec::with_capacity(sr * sc);
    for &r in &row_idx {
        for &c in &col_idx {
            let idx = r * ncols + c;
            let (xv, yv) = if is_1d {
                (x[c], y[r])
            } else {
                (x[idx], y[idx])
            };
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
    let mut vert_indices: Vec<Option<u32>> = vec![None; sr * sc];
    for r in 0..sr {
        for c in 0..sc {
            let idx = r * sc + c;
            let Some(p) = positions[idx] else {
                continue;
            };
            let pl = if c > 0 {
                positions[r * sc + (c - 1)]
            } else {
                None
            }
            .unwrap_or(p);
            let pr = if c + 1 < sc {
                positions[r * sc + (c + 1)]
            } else {
                None
            }
            .unwrap_or(p);
            let pd = if r > 0 {
                positions[(r - 1) * sc + c]
            } else {
                None
            }
            .unwrap_or(p);
            let pu = if r + 1 < sr {
                positions[(r + 1) * sc + c]
            } else {
                None
            }
            .unwrap_or(p);
            let du = pr - pl;
            let dv = pu - pd;
            let normal = du.cross(dv).normalize_or_zero();
            vert_indices[idx] = Some(b3.push_vert(p, normal, colors[idx]));
        }
    }

    for r in 0..(sr - 1) {
        for c in 0..(sc - 1) {
            let i00 = vert_indices[r * sc + c];
            let i01 = vert_indices[r * sc + (c + 1)];
            let i11 = vert_indices[(r + 1) * sc + (c + 1)];
            let i10 = vert_indices[(r + 1) * sc + c];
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

    let max_wire_dim = 128usize;
    let step_r = (nrows / max_wire_dim).max(1);
    let step_c = (ncols / max_wire_dim).max(1);
    let mut row_idx: Vec<usize> = (0..nrows).step_by(step_r).collect();
    if *row_idx.last().unwrap_or(&0) != nrows - 1 {
        row_idx.push(nrows - 1);
    }
    let mut col_idx: Vec<usize> = (0..ncols).step_by(step_c).collect();
    if *col_idx.last().unwrap_or(&0) != ncols - 1 {
        col_idx.push(ncols - 1);
    }

    let get_p = |r: usize, c: usize| -> Option<Vec3> {
        let idx = r * ncols + c;
        let (xv, yv) = if is_1d {
            (x[c], y[r])
        } else {
            (x[idx], y[idx])
        };
        mapper.to_norm(xv, yv, z[idx]).map(|p| p + nudge)
    };

    for ri in 0..row_idx.len() {
        let r = row_idx[ri];
        for ci in 0..col_idx.len() {
            let c = col_idx[ci];
            let Some(p) = get_p(r, c) else {
                continue;
            };
            if ci + 1 < col_idx.len()
                && let Some(pr) = get_p(r, col_idx[ci + 1])
            {
                b3.push_line(p, pr, wire_col);
            }
            if ri + 1 < row_idx.len()
                && let Some(pd) = get_p(row_idx[ri + 1], c)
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
    spec: &FigureSpec,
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
        let cmap = resolve_cmap(spec, colormap.unwrap_or(&theme.cmap_sequential));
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
        b3.push_icosphere(
            center,
            pt_radius_norm,
            color_to_arr(pt_col, alpha),
            subdivide,
        );
    }
    Ok(())
}

fn clean_sorted_boundaries(boundaries: &[f64]) -> Option<Vec<f64>> {
    let mut clean: Vec<f64> = boundaries
        .iter()
        .copied()
        .filter(|b| b.is_finite())
        .collect();
    if clean.len() < 2 {
        return None;
    }
    if !clean.windows(2).all(|w| w[0] <= w[1]) {
        clean.sort_by(|a, b| a.total_cmp(b));
    }
    clean.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0));
    if clean.len() < 2 {
        return None;
    }
    Some(clean)
}

fn colorbar_value_to_frac(v: f64, vmin: f64, vmax: f64, norm: &ColorNorm) -> Option<f64> {
    if !v.is_finite() {
        return None;
    }
    match norm {
        ColorNorm::Boundary(edges)
        | ColorNorm::Discrete {
            boundaries: edges, ..
        }
        | ColorNorm::Segmented(edges) => {
            if let Some(clean) = clean_sorted_boundaries(edges) {
                let n_bins = clean.len() - 1;
                let lo = clean[0];
                let hi = clean[n_bins];
                let span = (hi - lo).abs();
                if span < 1e-30 {
                    return None;
                }
                let tol = 1e-6 * span;
                if v < lo - tol || v > hi + tol {
                    return None;
                }
                if v <= lo {
                    return Some(0.0);
                }
                if v >= hi {
                    return Some(1.0);
                }
                let idx = clean
                    .partition_point(|&b| b <= v)
                    .saturating_sub(1)
                    .min(n_bins - 1);
                let e0 = clean[idx];
                let e1 = clean[idx + 1];
                let local = if (e1 - e0).abs() < 1e-30 {
                    0.0
                } else {
                    ((v - e0) / (e1 - e0)).clamp(0.0, 1.0)
                };
                return Some(((idx as f64 + local) / n_bins as f64).clamp(0.0, 1.0));
            }
        }
        _ => {}
    }

    if !vmin.is_finite() || !vmax.is_finite() {
        return None;
    }
    let (lo, hi) = if vmin <= vmax {
        (vmin, vmax)
    } else {
        (vmax, vmin)
    };
    let span = hi - lo;
    if span.abs() < 1e-30 {
        return None;
    }
    let raw_u = (v - lo) / span;
    if !(-1e-6..=1.0 + 1e-6).contains(&raw_u) {
        return None;
    }
    let u = match norm {
        ColorNorm::Log | ColorNorm::SymLog { .. } => norm.normalize(v, lo, hi),
        _ => raw_u,
    };
    Some(u.clamp(0.0, 1.0))
}

fn adjust_colorbar_rect_and_label(
    mut bar_rect: Rect,
    horizontal: bool,
    label: Option<&PositionedText>,
    fig_w: f64,
    fig_h: f64,
) -> (Rect, Option<PositionedText>) {
    let Some(orig_lbl) = label else {
        return (bar_rect, None);
    };
    let mut lbl = orig_lbl.clone();
    if !fig_w.is_finite() || !fig_h.is_finite() || fig_w <= 8.0 || fig_h <= 8.0 {
        return (bar_rect, Some(lbl));
    }
    let margin = 2.0;
    let (tw, th) = estimate_text_size(&lbl.text, lbl.font_size, lbl.weight == FontWeight::Bold);
    let (sin_r, cos_r) = lbl.rotation_deg.to_radians().sin_cos();
    let box_w = tw * cos_r.abs() + th * sin_r.abs();
    let box_h = tw * sin_r.abs() + th * cos_r.abs();
    let (left_ext, right_ext) = match lbl.align {
        TextAlign::Left => (0.5 * th * sin_r.abs(), box_w - 0.5 * th * sin_r.abs()),
        TextAlign::Right => (box_w - 0.5 * th * sin_r.abs(), 0.5 * th * sin_r.abs()),
        TextAlign::Center => (0.5 * box_w, 0.5 * box_w),
    };
    let half_h = 0.5 * box_h;

    if horizontal {
        if lbl.x > bar_rect.right() && lbl.x + right_ext > fig_w - margin {
            let overflow = (lbl.x + right_ext) - (fig_w - margin);
            let shrink = overflow.min((bar_rect.width - 12.0).max(0.0));
            bar_rect.width -= shrink;
            lbl.x -= shrink;
        } else if lbl.x < bar_rect.x && lbl.x - left_ext < margin {
            let overflow = margin - (lbl.x - left_ext);
            let shrink = overflow.min((bar_rect.width - 12.0).max(0.0));
            bar_rect.x += shrink;
            bar_rect.width -= shrink;
            lbl.x += shrink;
        }
    } else if lbl.y < bar_rect.y && lbl.y - half_h < margin {
        let overflow = margin - (lbl.y - half_h);
        let shrink = overflow.min((bar_rect.height - 12.0).max(0.0));
        bar_rect.y += shrink;
        bar_rect.height -= shrink;
        lbl.y += shrink;
    } else if lbl.y > bar_rect.bottom() && lbl.y + half_h > fig_h - margin {
        let overflow = (lbl.y + half_h) - (fig_h - margin);
        let shrink = overflow.min((bar_rect.height - 12.0).max(0.0));
        bar_rect.height -= shrink;
        lbl.y -= shrink;
    }

    let min_x = margin + left_ext;
    let max_x = fig_w - margin - right_ext;
    if min_x <= max_x {
        lbl.x = lbl.x.clamp(min_x, max_x);
    }
    let min_y = margin + half_h;
    let max_y = fig_h - margin - half_h;
    if min_y <= max_y {
        lbl.y = lbl.y.clamp(min_y, max_y);
    }
    (bar_rect, Some(lbl))
}

#[allow(clippy::too_many_arguments)]
fn tessellate_colorbar(
    b2: &mut MeshBuilder2D,
    labels: &mut Vec<TextLabel>,
    cb: &ColorbarLayout,
    spec: &FigureSpec,
    theme: &Theme,
    fig_w: f64,
    fig_h: f64,
) -> Result<(), WgpuError> {
    if let Some(fr) = cb.frame_rect {
        let bg = color_to_arr(theme.axes_facecolor, cb.frame_alpha);
        let edge = color_to_arr(theme.axes_edgecolor, 1.0);
        b2.push_rect(fr.x, fr.y, fr.width, fr.height, bg);
        b2.push_rect_outline(fr.x, fr.y, fr.width, fr.height, theme.axes_linewidth, edge);
    }
    let (full, adjusted_label) = if cb.frame_rect.is_some() {
        (cb.bar_rect, cb.label.clone())
    } else {
        adjust_colorbar_rect_and_label(cb.bar_rect, cb.horizontal, cb.label.as_ref(), fig_w, fig_h)
    };
    if !full.x.is_finite()
        || !full.y.is_finite()
        || !full.width.is_finite()
        || !full.height.is_finite()
        || full.width <= 0.0
        || full.height <= 0.0
    {
        return Ok(());
    }
    let has_min = matches!(cb.extend, ColorbarExtend::Min | ColorbarExtend::Both);
    let has_max = matches!(cb.extend, ColorbarExtend::Max | ColorbarExtend::Both);
    let thickness = if cb.horizontal {
        full.height
    } else {
        full.width
    };
    let full_len = if cb.horizontal {
        full.width
    } else {
        full.height
    };
    let cap_len = if has_min || has_max {
        if let Some(custom_cap) = cb.extend_size_pt.filter(|v| v.is_finite() && *v > 0.0) {
            custom_cap.min(0.35 * full_len)
        } else {
            (0.7 * thickness).min(0.18 * full_len).max(0.0)
        }
    } else {
        0.0
    };
    let min_in = if has_min { cap_len } else { 0.0 };
    let max_in = if has_max { cap_len } else { 0.0 };
    let r = if cb.horizontal {
        Rect::new(
            full.x + min_in,
            full.y,
            (full.width - min_in - max_in).max(1.0),
            full.height,
        )
    } else {
        Rect::new(
            full.x,
            full.y + max_in,
            full.width,
            (full.height - min_in - max_in).max(1.0),
        )
    };
    let cmap = resolve_cmap(spec, &cb.colormap);
    let sample_col = |t: f64| -> [f32; 4] {
        let clamped = if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) };
        let u = if cb.reverse { 1.0 - clamped } else { clamped };
        color_to_arr(cmap.sample(u), 1.0)
    };
    let stops = 64usize;

    let (lo_v, hi_v) = if cb.vmin <= cb.vmax {
        (cb.vmin, cb.vmax)
    } else {
        (cb.vmax, cb.vmin)
    };
    let span = hi_v - lo_v;
    let valid_span = lo_v.is_finite() && hi_v.is_finite() && span.abs() >= 1e-30;

    let discrete_edges: Option<(Vec<f64>, Option<&ColorNorm>)> = match &cb.norm {
        ColorNorm::Boundary(edges) => clean_sorted_boundaries(edges).map(|c| (c, None)),
        ColorNorm::Discrete { boundaries, inner } => {
            clean_sorted_boundaries(boundaries).map(|c| (c, Some(inner.as_ref())))
        }
        _ => None,
    };

    if let Some((clean, inner_norm)) = &discrete_edges {
        let n_bins = clean.len() - 1;
        let lo_b = clean[0];
        let hi_b = clean[n_bins];

        for b in 0..n_bins {
            let t = if let Some(inner) = inner_norm {
                let center = 0.5 * (clean[b] + clean[b + 1]);
                if (hi_b - lo_b).abs() < 1e-30 {
                    inner.normalize(center, lo_v, hi_v)
                } else {
                    inner.normalize(center, lo_b, hi_b)
                }
            } else {
                (b as f64 + 0.5) / n_bins as f64
            };
            let col = sample_col(t);
            let f0 = b as f64 / n_bins as f64;
            let f1 = (b + 1) as f64 / n_bins as f64;
            if cb.horizontal {
                let x0 = r.x + f0 * r.width;
                let x1 = r.x + f1 * r.width;
                b2.push_rect(x0, r.y, (x1 - x0).max(0.0), r.height, col);
            } else {
                let y1 = r.bottom() - f0 * r.height;
                let y0 = r.bottom() - f1 * r.height;
                b2.push_rect(r.x, y0, r.width, (y1 - y0).abs(), col);
            }
        }
    } else {
        let mut ts: Vec<f64> = (0..stops).map(|s| s as f64 / (stops - 1) as f64).collect();
        if let ColorNorm::TwoSlope { vcenter } | ColorNorm::Diverging { vcenter, .. } = cb.norm
            && valid_span
            && vcenter.is_finite()
        {
            let tc = ((vcenter - lo_v) / span).clamp(0.0, 1.0);
            if tc > 0.0 && tc < 1.0 {
                ts.push(tc);
                ts.sort_by(f64::total_cmp);
                ts.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
            }
        }
        let n_ts = ts.len();
        let base = b2.verts.len() as u32;
        for &t in &ts {
            let sample_t = match &cb.norm {
                ColorNorm::TwoSlope { .. }
                | ColorNorm::Diverging { .. }
                | ColorNorm::Power { .. }
                    if valid_span =>
                {
                    cb.norm.normalize(lo_v + t * span, lo_v, hi_v)
                }
                _ => t,
            };
            let col = sample_col(sample_t);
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

    if cb.extend_rect {
        if has_min {
            let col = sample_col(0.0);
            if cb.horizontal {
                b2.push_rect(full.x, r.y, (r.x - full.x).max(0.0), r.height, col);
            } else {
                b2.push_rect(
                    r.x,
                    r.bottom(),
                    r.width,
                    (full.bottom() - r.bottom()).max(0.0),
                    col,
                );
            }
        }
        if has_max {
            let col = sample_col(1.0);
            if cb.horizontal {
                b2.push_rect(
                    r.right(),
                    r.y,
                    (full.right() - r.right()).max(0.0),
                    r.height,
                    col,
                );
            } else {
                b2.push_rect(r.x, full.y, r.width, (r.y - full.y).max(0.0), col);
            }
        }
        if theme.colorbar_frameon && theme.axes_linewidth > 0.0 {
            let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
            b2.push_rect_outline(
                full.x,
                full.y,
                full.width,
                full.height,
                theme.axes_linewidth,
                edge_col,
            );
        }
    } else {
        if has_min {
            let col = sample_col(0.0);
            let pts = if cb.horizontal {
                [(r.x, r.y), (full.x, r.center_y()), (r.x, r.bottom())]
            } else {
                [
                    (r.x, r.bottom()),
                    (r.center_x(), full.bottom()),
                    (r.right(), r.bottom()),
                ]
            };
            b2.push_convex_poly(&pts, col);
        }

        if has_max {
            let col = sample_col(1.0);
            let pts = if cb.horizontal {
                [
                    (r.right(), r.y),
                    (full.right(), r.center_y()),
                    (r.right(), r.bottom()),
                ]
            } else {
                [(r.x, r.y), (r.center_x(), full.y), (r.right(), r.y)]
            };
            b2.push_convex_poly(&pts, col);
        }

        if theme.colorbar_frameon && theme.axes_linewidth > 0.0 {
            let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
            let lw = theme.axes_linewidth;
            if !has_min && !has_max {
                b2.push_rect_outline(r.x, r.y, r.width, r.height, lw, edge_col);
            } else {
                // Trace one seamless outer perimeter polygon (no internal seam line across cap bases)
                let mut perim: Vec<(f64, f64)> = Vec::with_capacity(7);
                if cb.horizontal {
                    perim.push((r.x, r.y));
                    perim.push((r.right(), r.y));
                    if has_max {
                        perim.push((full.right(), r.center_y()));
                    }
                    perim.push((r.right(), r.bottom()));
                    perim.push((r.x, r.bottom()));
                    if has_min {
                        perim.push((full.x, r.center_y()));
                    }
                } else {
                    perim.push((r.x, r.y));
                    if has_max {
                        perim.push((r.center_x(), full.y));
                    }
                    perim.push((r.right(), r.y));
                    perim.push((r.right(), r.bottom()));
                    if has_min {
                        perim.push((r.center_x(), full.bottom()));
                    }
                    perim.push((r.x, r.bottom()));
                }
                if let Some(&first) = perim.first() {
                    perim.push(first);
                }
                b2.push_solid_polyline(&perim, lw, edge_col);
            }
        }
    }

    if cb.draw_edges
        && let Some((clean, _)) = &discrete_edges
    {
        let n_bins = clean.len() - 1;
        let edge_col = color_to_arr(theme.axes_edgecolor, 1.0);
        let edge_lw = theme.axes_linewidth.max(0.5);
        let mut draw_divider = |f: f64| {
            if cb.horizontal {
                let ex = r.x + f * r.width;
                b2.push_line_segment(ex, r.y, ex, r.bottom(), edge_lw, edge_col);
            } else {
                let ey = r.bottom() - f * r.height;
                b2.push_line_segment(r.x, ey, r.right(), ey, edge_lw, edge_col);
            }
        };
        for b in 1..n_bins {
            draw_divider(b as f64 / n_bins as f64);
        }
        if has_min {
            draw_divider(0.0);
        }
        if has_max {
            draw_divider(1.0);
        }
    }

    let tick_len = cb
        .tick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let tick_dir = cb.tick_dir.unwrap_or(TickDirection::Out);
    let outward_len = match tick_dir {
        TickDirection::In => 0.0,
        TickDirection::Out | TickDirection::InOut => tick_len,
    };
    let tick_w = theme.tick_major_width;
    let tick_pad = theme.tick_major_pad;
    let tick_col = color_to_arr(theme.tick_color, 1.0);
    let tick_side = match (cb.horizontal, cb.tick_loc) {
        (true, Some(s @ (Side::Top | Side::Bottom))) => s,
        (false, Some(s @ (Side::Left | Side::Right))) => s,
        _ => cb.side,
    };

    let mut mapped_ticks: Vec<(f64, &str)> = cb
        .ticks
        .major
        .iter()
        .filter_map(|t| {
            colorbar_value_to_frac(t.value, cb.vmin, cb.vmax, &cb.norm)
                .map(|u| (u, t.label.as_str()))
        })
        .collect();
    mapped_ticks.sort_by(|a, b| a.0.total_cmp(&b.0));

    let tick_fs = cb
        .tick_label_size
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(theme.tick_label_size);
    let mut last_horiz_right = f64::NEG_INFINITY;
    let mut last_vert_top = f64::INFINITY;
    for (u, lbl_text) in mapped_ticks {
        let (tw, th) = estimate_text_size(lbl_text, tick_fs, false);

        match tick_side {
            Side::Right => {
                let ty = r.bottom() - u * r.height;
                if tick_len > 0.0 {
                    let (x1, x2) = tick_endpoints(r.right(), tick_len, tick_dir, true);
                    b2.push_line_segment(x1, ty, x2, ty, tick_w, tick_col);
                }
                if !lbl_text.is_empty()
                    && (cb.explicit_ticks || ty + 0.5 * th <= last_vert_top - 1.0)
                {
                    last_vert_top = ty - 0.5 * th;
                    labels.push(TextLabel {
                        text: lbl_text.to_string(),
                        x_pt: r.right() + outward_len + tick_pad,
                        y_pt: ty,
                        font_size_pt: tick_fs,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align: TextAlign::Left,
                        rotation_deg: 0.0,
                        border_color: None,
                        border_width_pt: 0.0,
                        bbox: None,
                        linespacing: None,
                        italic: false,
                    });
                }
            }
            Side::Left => {
                let ty = r.bottom() - u * r.height;
                if tick_len > 0.0 {
                    let (x1, x2) = tick_endpoints(r.x, tick_len, tick_dir, false);
                    b2.push_line_segment(x1, ty, x2, ty, tick_w, tick_col);
                }
                if !lbl_text.is_empty()
                    && (cb.explicit_ticks || ty + 0.5 * th <= last_vert_top - 1.0)
                {
                    last_vert_top = ty - 0.5 * th;
                    labels.push(TextLabel {
                        text: lbl_text.to_string(),
                        x_pt: r.x - outward_len - tick_pad,
                        y_pt: ty,
                        font_size_pt: tick_fs,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align: TextAlign::Right,
                        rotation_deg: 0.0,
                        border_color: None,
                        border_width_pt: 0.0,
                        bbox: None,
                        linespacing: None,
                        italic: false,
                    });
                }
            }
            Side::Bottom => {
                let tx = r.x + u * r.width;
                if tick_len > 0.0 {
                    let (y1, y2) = tick_endpoints(r.bottom(), tick_len, tick_dir, true);
                    b2.push_line_segment(tx, y1, tx, y2, tick_w, tick_col);
                }
                if !lbl_text.is_empty()
                    && (cb.explicit_ticks || tx - 0.5 * tw >= last_horiz_right + 1.5)
                {
                    last_horiz_right = tx + 0.5 * tw;
                    labels.push(TextLabel {
                        text: lbl_text.to_string(),
                        x_pt: tx,
                        y_pt: r.bottom() + outward_len + tick_pad + 0.5 * th,
                        font_size_pt: tick_fs,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align: TextAlign::Center,
                        rotation_deg: 0.0,
                        border_color: None,
                        border_width_pt: 0.0,
                        bbox: None,
                        linespacing: None,
                        italic: false,
                    });
                }
            }
            Side::Top => {
                let tx = r.x + u * r.width;
                if tick_len > 0.0 {
                    let (y1, y2) = tick_endpoints(r.y, tick_len, tick_dir, false);
                    b2.push_line_segment(tx, y1, tx, y2, tick_w, tick_col);
                }
                if !lbl_text.is_empty()
                    && (cb.explicit_ticks || tx - 0.5 * tw >= last_horiz_right + 1.5)
                {
                    last_horiz_right = tx + 0.5 * tw;
                    labels.push(TextLabel {
                        text: lbl_text.to_string(),
                        x_pt: tx,
                        y_pt: r.y - outward_len - tick_pad - 0.5 * th,
                        font_size_pt: tick_fs,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align: TextAlign::Center,
                        rotation_deg: 0.0,
                        border_color: None,
                        border_width_pt: 0.0,
                        bbox: None,
                        linespacing: None,
                        italic: false,
                    });
                }
            }
        }
    }

    if cb.minor_ticks && tick_len > 0.0 {
        let minor_len = (tick_len * 0.6).min(theme.tick_minor_size.max(tick_len * 0.5));
        let minor_w = theme.tick_minor_width;
        for &mv in &cb.ticks.minor {
            let Some(u) = colorbar_value_to_frac(mv, cb.vmin, cb.vmax, &cb.norm) else {
                continue;
            };
            match tick_side {
                Side::Right => {
                    let ty = r.bottom() - u * r.height;
                    let (x1, x2) = tick_endpoints(r.right(), minor_len, tick_dir, true);
                    b2.push_line_segment(x1, ty, x2, ty, minor_w, tick_col);
                }
                Side::Left => {
                    let ty = r.bottom() - u * r.height;
                    let (x1, x2) = tick_endpoints(r.x, minor_len, tick_dir, false);
                    b2.push_line_segment(x1, ty, x2, ty, minor_w, tick_col);
                }
                Side::Bottom => {
                    let tx = r.x + u * r.width;
                    let (y1, y2) = tick_endpoints(r.bottom(), minor_len, tick_dir, true);
                    b2.push_line_segment(tx, y1, tx, y2, minor_w, tick_col);
                }
                Side::Top => {
                    let tx = r.x + u * r.width;
                    let (y1, y2) = tick_endpoints(r.y, minor_len, tick_dir, false);
                    b2.push_line_segment(tx, y1, tx, y2, minor_w, tick_col);
                }
            }
        }
    }

    if let Some(lbl) = &adjusted_label {
        push_positioned_label(labels, lbl);
    }

    Ok(())
}

fn rounded_rect_pts_2d(r: Rect, radius: f64) -> Vec<(f64, f64)> {
    let rx = radius.clamp(0.0, 0.5 * r.width.min(r.height));
    if rx <= 1e-4 {
        return vec![
            (r.x, r.y),
            (r.right(), r.y),
            (r.right(), r.bottom()),
            (r.x, r.bottom()),
        ];
    }
    let segs = 6usize;
    let mut pts = Vec::with_capacity(4 * (segs + 1));
    let corners = [
        (r.right() - rx, r.y + rx, -std::f64::consts::FRAC_PI_2, 0.0),
        (
            r.right() - rx,
            r.bottom() - rx,
            0.0,
            std::f64::consts::FRAC_PI_2,
        ),
        (
            r.x + rx,
            r.bottom() - rx,
            std::f64::consts::FRAC_PI_2,
            std::f64::consts::PI,
        ),
        (
            r.x + rx,
            r.y + rx,
            std::f64::consts::PI,
            1.5 * std::f64::consts::PI,
        ),
    ];
    for (cx, cy, a0, a1) in corners {
        for k in 0..=segs {
            let a = a0 + (a1 - a0) * (k as f64) / (segs as f64);
            pts.push((cx + rx * a.cos(), cy + rx * a.sin()));
        }
    }
    pts
}

fn wgpu_swatch_kind_tag(kind: &LegendSwatchKind) -> u8 {
    match kind {
        LegendSwatchKind::Line { .. } => 0,
        LegendSwatchKind::Marker { .. } => 1,
        LegendSwatchKind::Patch => 2,
        LegendSwatchKind::Tuple(_) => 3,
    }
}

fn tessellate_legend_swatch(
    b2: &mut MeshBuilder2D,
    sr: Rect,
    entry: &plotato_core::LegendEntry,
    item_msize: Option<f64>,
    item_ec: Option<Color>,
    item_hatch: Option<HatchPattern>,
    theme: &Theme,
) {
    let cy = sr.center_y();
    let col = entry.color;
    let m_fill = entry.markerfacecolor.unwrap_or(col);
    let m_edge = item_ec.filter(|ec| ec.a > 0.0);
    let ew = match (m_edge, entry.markeredgewidth) {
        (Some(_), Some(w)) if w.is_finite() && w >= 0.0 => w,
        (Some(_), _) => 0.7,
        (None, _) => 0.0,
    };
    match &entry.kind {
        LegendSwatchKind::Line {
            linewidth,
            linestyle,
            marker,
        } => {
            if *linestyle != LineStyle::None && *linewidth > 0.0 && col.a > 0.0 {
                b2.push_polyline(
                    &[(sr.x, cy), (sr.right(), cy)],
                    *linewidth,
                    *linestyle,
                    color_to_arr(col, 1.0),
                );
            }
            if *marker != MarkerShape::None {
                let msize = item_msize
                    .filter(|s| s.is_finite() && *s > 0.0)
                    .map(|s| s.min((sr.height * 1.4).max(3.5)))
                    .unwrap_or_else(|| theme.marker_size.min(sr.height.max(3.5)));
                b2.push_marker(*marker, sr.center_x(), cy, msize, m_fill, m_edge, ew, 1.0);
            }
        }
        LegendSwatchKind::Marker { marker } => {
            let msize = item_msize
                .filter(|s| s.is_finite() && *s > 0.0)
                .map(|s| s.min((sr.height * 1.4).max(3.5)))
                .unwrap_or_else(|| theme.marker_size.min((sr.height * 0.95).max(3.5)));
            b2.push_marker(*marker, sr.center_x(), cy, msize, m_fill, m_edge, ew, 1.0);
        }
        LegendSwatchKind::Patch => {
            b2.push_rect(sr.x, sr.y, sr.width, sr.height, color_to_arr(col, 1.0));
            if let Some(hatch) = item_hatch.filter(|h| !h.is_none()) {
                let hcol = tessellate_v3::resolve_hatch_color(col, item_ec, theme, 1.0);
                tessellate_v3::push_hatch_rect(b2, sr.x, sr.y, sr.width, sr.height, hatch, hcol);
            }
            let ec = item_ec.unwrap_or(theme.patch_edgecolor);
            if ec.a > 0.0 && theme.patch_linewidth > 0.0 {
                b2.push_rect_outline(
                    sr.x,
                    sr.y,
                    sr.width,
                    sr.height,
                    theme.patch_linewidth,
                    color_to_arr(ec, 1.0),
                );
            }
        }
        LegendSwatchKind::Tuple(sub_entries) => {
            let n = sub_entries.len();
            if n == 0 {
                return;
            }
            let first_tag = wgpu_swatch_kind_tag(&sub_entries[0].kind);
            let homogeneous = n > 1
                && sub_entries
                    .iter()
                    .all(|s| wgpu_swatch_kind_tag(&s.kind) == first_tag);
            for (k, sub) in sub_entries.iter().enumerate() {
                let sub_rect = if homogeneous {
                    let sub_w = sr.width / (n as f64);
                    Rect::new(sr.x + (k as f64) * sub_w, sr.y, sub_w, sr.height)
                } else {
                    sr
                };
                tessellate_legend_swatch(
                    b2,
                    sub_rect,
                    sub,
                    sub.markersize,
                    sub.edgecolor,
                    sub.hatch,
                    theme,
                );
            }
        }
    }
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
        let rx = if legend.fancybox { 3.5 } else { 0.0 };
        if legend.shadow {
            let sh = Rect::new(r.x + 2.0, r.y + 2.0, r.width, r.height);
            let shadow_col = color_to_arr(Color::BLACK, 0.18);
            if rx > 0.0 {
                let pts = rounded_rect_pts_2d(sh, rx);
                b2.push_convex_poly(&pts, shadow_col);
            } else {
                b2.push_rect(sh.x, sh.y, sh.width, sh.height, shadow_col);
            }
        }
        let fill_col = color_to_arr(legend.facecolor, legend.framealpha);
        let edge_col = color_to_arr(legend.edgecolor, 1.0);
        if rx > 0.0 {
            let pts = rounded_rect_pts_2d(r, rx);
            b2.push_convex_poly(&pts, fill_col);
            let mut closed = pts;
            if let Some(&first) = closed.first() {
                closed.push(first);
            }
            b2.push_solid_polyline(&closed, theme.axes_linewidth, edge_col);
        } else {
            b2.push_rect(r.x, r.y, r.width, r.height, fill_col);
            b2.push_rect_outline(r.x, r.y, r.width, r.height, theme.axes_linewidth, edge_col);
        }
    }

    if let Some(title) = &legend.title {
        push_positioned_label(labels, title);
    }

    for item in &legend.items {
        let sr = item.swatch_rect;
        let item_msize = item.markersize.or(item.entry.markersize);
        let item_ec = item.edgecolor.or(item.entry.edgecolor);
        let item_hatch = item.hatch.or(item.entry.hatch);
        tessellate_legend_swatch(b2, sr, &item.entry, item_msize, item_ec, item_hatch, theme);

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
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_wcs_graticules(
    b2: &mut MeshBuilder2D,
    wcs: &WcsSpec,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    invert_x: bool,
    invert_y: bool,
    has_img: bool,
    theme: &Theme,
    mapper: &DataMapper2D<'_>,
    need_primary_struct: bool,
) -> Option<WcsGridOverlay> {
    let mut pts = Vec::with_capacity(64);
    let draw_primary = wcs.show_grid && wcs.grid_alpha > 0.0;
    let primary_grid = if draw_primary || need_primary_struct {
        let wcs_grid =
            plotato_geo::compute_wcs_grid(wcs, x_bounds, y_bounds, invert_x, invert_y, 5);
        if draw_primary {
            let ls = LineStyle::from_str_spec(&wcs.grid_linestyle).unwrap_or(LineStyle::Dashed);
            if ls != LineStyle::None {
                let base_col = wcs
                    .grid_color_hex
                    .as_deref()
                    .and_then(|h| Color::from_hex(h).ok())
                    .unwrap_or_else(|| {
                        if has_img {
                            Color::WHITE
                        } else {
                            theme.grid_color
                        }
                    });
                let grid_col = color_to_arr(base_col, wcs.grid_alpha);
                let grid_lw = if wcs.grid_linewidth.is_finite() && wcs.grid_linewidth > 0.0 {
                    wcs.grid_linewidth
                } else {
                    theme.grid_linewidth.max(0.55)
                };
                for line in &wcs_grid.grid_polylines {
                    pts.clear();
                    for &(px, py) in line {
                        if let Some(mp) = mapper.map_point(px, py) {
                            pts.push(mp);
                        }
                    }
                    if pts.len() >= 2 {
                        b2.push_polyline(&pts, grid_lw, ls, grid_col);
                    }
                }
            }
        }
        Some(wcs_grid)
    } else {
        None
    };

    for overlay in &wcs.overlays {
        if !overlay.show_grid || overlay.grid_alpha <= 0.0 {
            continue;
        }
        let ov_ls = LineStyle::from_str_spec(&overlay.grid_linestyle).unwrap_or(LineStyle::Dotted);
        if ov_ls == LineStyle::None {
            continue;
        }
        let ov_base = overlay
            .grid_color_hex
            .as_deref()
            .and_then(|h| Color::from_hex(h).ok())
            .unwrap_or_else(|| Color::from_hex("#00D4FF").unwrap_or(Color::WHITE));
        let ov_col = color_to_arr(ov_base, overlay.grid_alpha);
        let ov_lw = if overlay.grid_linewidth.is_finite() && overlay.grid_linewidth > 0.0 {
            overlay.grid_linewidth
        } else {
            0.6
        };
        let og = plotato_geo::compute_wcs_overlay_grid(
            wcs, overlay, x_bounds, y_bounds, invert_x, invert_y, 5,
        );
        for line in &og.grid_polylines {
            pts.clear();
            for &(px, py) in line {
                if let Some(mp) = mapper.map_point(px, py) {
                    pts.push(mp);
                }
            }
            if pts.len() >= 2 {
                b2.push_polyline(&pts, ov_lw, ov_ls, ov_col);
            }
        }
    }

    primary_grid
}

fn tessellate_wcs_beam(
    b2: &mut MeshBuilder2D,
    wcs: &WcsSpec,
    beam: &WcsBeamSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    has_img: bool,
    theme: &Theme,
) {
    let pb = al.plot_box;
    if pb.width <= 0.0
        || pb.height <= 0.0
        || !beam.major_deg.is_finite()
        || !beam.minor_deg.is_finite()
        || beam.major_deg <= 0.0
        || beam.minor_deg <= 0.0
    {
        return;
    }

    let x_span_px = (al.x_bounds.1 - al.x_bounds.0).abs().max(1e-9);
    let y_span_px = (al.y_bounds.1 - al.y_bounds.0).abs().max(1e-9);
    let pt_per_px_x = pb.width / x_span_px;
    let pt_per_px_y = pb.height / y_span_px;
    let pt_per_px = 0.5 * (pt_per_px_x + pt_per_px_y);

    let mid_px = 0.5 * (al.x_bounds.0 + al.x_bounds.1);
    let mid_py = 0.5 * (al.y_bounds.0 + al.y_bounds.1);
    let (mid_scale, _) = wcs.local_scale_and_north(mid_px, mid_py);
    let est_r = (0.5 * beam.major_deg.max(beam.minor_deg) / mid_scale * pt_per_px)
        .clamp(2.0, 0.35 * pb.width.min(pb.height));

    let corner = beam.corner.trim().to_ascii_lowercase();
    let is_right = corner.contains("right");
    let is_top = corner.contains("top");
    let pad_x = beam.pad_frac.clamp(0.0, 0.4) * pb.width;
    let pad_y = beam.pad_frac.clamp(0.0, 0.4) * pb.height;
    let box_pad = if beam.frame { 4.0 } else { 0.0 };

    let cx_pt = if is_right {
        pb.right() - pad_x - est_r - box_pad
    } else {
        pb.x + pad_x + est_r + box_pad
    };
    let cy_pt = if is_top {
        pb.y + pad_y + est_r + box_pad
    } else {
        pb.bottom() - pad_y - est_r - box_pad
    };

    let tx = ((cx_pt - pb.x) / pb.width).clamp(0.0, 1.0);
    let ty = (1.0 - (cy_pt - pb.y) / pb.height).clamp(0.0, 1.0);
    let tx_d = if ax.config.invert_x { 1.0 - tx } else { tx };
    let ty_d = if ax.config.invert_y { 1.0 - ty } else { ty };
    let cx_px = al.x_bounds.0 + tx_d * (al.x_bounds.1 - al.x_bounds.0);
    let cy_px = al.y_bounds.0 + ty_d * (al.y_bounds.1 - al.y_bounds.0);

    let (deg_per_px, (nx_px, ny_px)) = wcs.local_scale_and_north(cx_px, cy_px);
    let a_pt =
        (0.5 * beam.major_deg / deg_per_px * pt_per_px).clamp(1.5, 0.35 * pb.width.min(pb.height));
    let b_pt =
        (0.5 * beam.minor_deg / deg_per_px * pt_per_px).clamp(1.5, 0.35 * pb.width.min(pb.height));

    // North direction in canvas space (+x right, +y down)
    let sx_c = if ax.config.invert_x { -1.0 } else { 1.0 } * pt_per_px_x;
    let sy_c = if ax.config.invert_y { 1.0 } else { -1.0 } * pt_per_px_y;
    let vx = nx_px * sx_c;
    let vy = ny_px * sy_c;
    let north_angle = vy.atan2(vx);

    let flip = (if ax.config.invert_x { -1.0 } else { 1.0 })
        * (if ax.config.invert_y { -1.0 } else { 1.0 });
    let det = wcs.cd[0][0] * wcs.cd[1][1] - wcs.cd[0][1] * wcs.cd[1][0];
    let pa_sign = if det * flip <= 0.0 { 1.0 } else { -1.0 };
    let rot_angle = north_angle - pa_sign * beam.pa_deg.to_radians();

    let (sin_r, cos_r) = rot_angle.sin_cos();
    let u_maj = (cos_r, sin_r);
    let u_min = (-sin_r, cos_r);

    let segs = 48usize;
    let mut poly = Vec::with_capacity(segs + 1);
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for i in 0..segs {
        let ang = (i as f64 / segs as f64) * TAU;
        let (sa, ca) = ang.sin_cos();
        let ex = a_pt * ca;
        let ey = b_pt * sa;
        let px = cx_pt + ex * u_maj.0 + ey * u_min.0;
        let py = cy_pt + ex * u_maj.1 + ey * u_min.1;
        min_x = min_x.min(px);
        max_x = max_x.max(px);
        min_y = min_y.min(py);
        max_y = max_y.max(py);
        poly.push((px, py));
    }

    if beam.frame {
        let fx = min_x - box_pad;
        let fy = min_y - box_pad;
        let fw = (max_x - min_x) + 2.0 * box_pad;
        let fh = (max_y - min_y) + 2.0 * box_pad;
        let frame_bg = ax.config.facecolor.unwrap_or(Color::WHITE).with_alpha(0.82);
        b2.push_rect(fx, fy, fw, fh, color_to_arr(frame_bg, 1.0));
        b2.push_rect_outline(
            fx,
            fy,
            fw,
            fh,
            0.6,
            color_to_arr(theme.axes_edgecolor, 0.85),
        );
    }

    let default_fill = if beam.frame {
        Color::from_hex("#CBD5E1").unwrap_or(Color::WHITE)
    } else if has_img {
        Color::WHITE.with_alpha(0.75)
    } else {
        Color::from_hex("#94A3B8").unwrap_or(theme.axes_edgecolor)
    };
    let default_edge = if beam.frame || !has_img {
        theme.axes_edgecolor
    } else {
        Color::WHITE
    };

    let fill_col = beam
        .facecolor_hex
        .as_deref()
        .and_then(|h| Color::from_hex(h).ok())
        .unwrap_or(default_fill);
    let edge_col = beam
        .edgecolor_hex
        .as_deref()
        .and_then(|h| Color::from_hex(h).ok())
        .unwrap_or(default_edge);

    b2.push_convex_poly(&poly, color_to_arr(fill_col, 0.90));
    if let Some(&first) = poly.first() {
        poly.push(first);
    }
    b2.push_solid_polyline(&poly, 0.85, color_to_arr(edge_col, 1.0));
}

fn tessellate_wcs_scalebar(
    b2: &mut MeshBuilder2D,
    labels: &mut Vec<TextLabel>,
    wcs: &WcsSpec,
    sb_spec: &WcsScalebarSpec,
    al: &AxesLayout,
    has_img: bool,
    theme: &Theme,
) {
    let pb = al.plot_box;
    if pb.width <= 0.0
        || pb.height <= 0.0
        || !sb_spec.length_deg.is_finite()
        || sb_spec.length_deg <= 0.0
    {
        return;
    }

    let mid_px = 0.5 * (al.x_bounds.0 + al.x_bounds.1);
    let mid_py = 0.5 * (al.y_bounds.0 + al.y_bounds.1);
    let (deg_per_px, _) = wcs.local_scale_and_north(mid_px, mid_py);
    let x_span_px = (al.x_bounds.1 - al.x_bounds.0).abs().max(1e-9);
    let pt_per_px_x = pb.width / x_span_px;
    let bar_px = sb_spec.length_deg / deg_per_px;
    let bar_len_pt = (bar_px * pt_per_px_x).clamp(6.0, pb.width * 0.85);

    let lbl_text = sb_spec
        .label
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format_angular_length(sb_spec.length_deg));
    let (tw, th) = estimate_text_size(&lbl_text, theme.tick_label_size, false);

    let corner = sb_spec.corner.trim().to_ascii_lowercase();
    let is_left = corner.contains("left");
    let is_top = corner.contains("top");
    let pad_x = sb_spec.pad_frac.clamp(0.0, 0.4) * pb.width;
    let pad_y = sb_spec.pad_frac.clamp(0.0, 0.4) * pb.height;

    let box_pad_x = 5.0;
    let box_pad_y = 4.0;
    let tick_h = 2.5;
    let gap = 3.0;
    let inner_w = bar_len_pt.max(tw);
    let inner_h = th + gap + tick_h;
    let box_w = inner_w + 2.0 * box_pad_x;
    let box_h = inner_h + 2.0 * box_pad_y;

    let bx = if is_left {
        pb.x + pad_x
    } else {
        pb.right() - pad_x - box_w
    };
    let by = if is_top {
        pb.y + pad_y
    } else {
        pb.bottom() - pad_y - box_h
    };

    if sb_spec.frame {
        let frame_bg = Color::WHITE.with_alpha(0.82);
        b2.push_rect(bx, by, box_w, box_h, color_to_arr(frame_bg, 1.0));
        b2.push_rect_outline(
            bx,
            by,
            box_w,
            box_h,
            0.6,
            color_to_arr(theme.axes_edgecolor, 0.85),
        );
    }

    let default_col = if sb_spec.frame || !has_img {
        theme.axes_edgecolor
    } else {
        Color::WHITE
    };
    let bar_color = sb_spec
        .color_hex
        .as_deref()
        .and_then(|h| Color::from_hex(h).ok())
        .unwrap_or(default_col);
    let bar_arr = color_to_arr(bar_color, 1.0);
    let lw = if sb_spec.linewidth.is_finite() && sb_spec.linewidth > 0.0 {
        sb_spec.linewidth
    } else {
        1.8
    };

    let cx = bx + 0.5 * box_w;
    let x0 = cx - 0.5 * bar_len_pt;
    let x1 = cx + 0.5 * bar_len_pt;
    let bar_y = by + box_h - box_pad_y - tick_h;

    b2.push_line_segment(x0, bar_y, x1, bar_y, lw, bar_arr);
    let tick_lw = lw.min(1.2);
    b2.push_line_segment(x0, bar_y - tick_h, x0, bar_y + tick_h, tick_lw, bar_arr);
    b2.push_line_segment(x1, bar_y - tick_h, x1, bar_y + tick_h, tick_lw, bar_arr);

    labels.push(TextLabel {
        text: lbl_text,
        x_pt: cx,
        y_pt: by + box_pad_y + 0.5 * th,
        font_size_pt: theme.tick_label_size,
        weight: FontWeight::Normal,
        color: bar_color,
        align: TextAlign::Center,
        rotation_deg: 0.0,
        border_color: None,
        border_width_pt: 0.0,
        bbox: None,
        linespacing: None,
        italic: false,
    });
}
