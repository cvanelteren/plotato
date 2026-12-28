//! 2D/3D mesh builders, data mappers, and clipping primitives.

mod markers;
mod mesh3d;

use plotato_core::{ScaleKind, scale_normalize};
use plotato_layout::Rect;
use plotato_style::LineStyle;

use crate::context::Vertex2D;

pub(crate) use mesh3d::MeshBuilder3D;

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
    pub(crate) fn push_polyline_styled(
        &mut self,
        pts: &[(f64, f64)],
        width: f64,
        linestyle: LineStyle,
        dash: (Option<&[f64]>, Option<f64>),
        capstyle: Option<plotato_style::LineCap>,
        col: [f32; 4],
    ) {
        let (dash_pattern, dash_offset) = dash;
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
                    *drawing = (*dash_idx).is_multiple_of(2);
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
                        drawing = dash_idx.is_multiple_of(2);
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

/// Unified 3D coordinate frame alias retained for `tessellate/mod.rs` re-export compatibility.
pub(crate) use plotato_core::scene3d::Frame3D as Mapper3D;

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
