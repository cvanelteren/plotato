//! Parallel multi-subplot CPU rasterization for disjoint 2D Cartesian axes.
//!
//! When a figure contains `>= 2` eligible 2D Cartesian subplots whose conservative pixel
//! draw bounds (plot box, spines, host/twin ticks) are strictly pairwise disjoint and
//! no axis triggers an early label flush (`title_bbox`, `abc_bbox`, or boxed annotations),
//! each subplot is rasterized concurrently on Rayon worker threads into a thread-local
//! full-dimensions scratch `Pixmap` (zero coordinate translation -> 100% bit-identical
//! `tiny-skia` rasterization). Only the axis's tight bounding rectangle is cleared to
//! `fig_bg` before rendering and extracted back onto the main `Pixmap` in deterministic
//! axes order.

use std::cell::RefCell;

use plotato_core::axes_chrome::ticks::{AxisTickMetricsInput, resolve_axis_tick_metrics};
use plotato_core::axes_chrome::twins::{HostSpinesDrawn, resolve_twin_chrome};
use plotato_core::display_list::DisplayRect;
use plotato_core::{AxesProjection, AxesSpec, FigureSpec, TwinKind};
use plotato_layout::{AxesLayout, resolve_x_tick_sides, resolve_y_tick_sides};
use plotato_style::Color;
use rayon::prelude::*;
use resvg::tiny_skia::{IntSize, Pixmap};

use crate::WgpuError;
use crate::cpu_direct::primitives::{DirectMapper, to_skia_color};
use crate::cpu_direct::{RenderCtx, ScratchMaskGuard};
use crate::text::TextLabel;

use super::{render_axes_direct, spines, tick_endpoints};

const MAX_PARALLEL_SCRATCH_PIXMAP_BYTES: usize = 32 * 1024 * 1024;
const MAX_AXES_WORKERS: usize = 8;
const BOUND_AA_PAD_PX: f64 = 3.0;

thread_local! {
    static SCRATCH_AXES_PIXMAP: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static SCRATCH_TILE_POOL: RefCell<Vec<Vec<u8>>> = const { RefCell::new(Vec::new()) };
}

const MAX_TILE_POOL_SLOTS: usize = 32;
const MAX_TILE_POOL_SLOT_BYTES: usize = 4 * 1024 * 1024;

fn take_tile_buffers(plans: &[(&AxesSpec, &AxesLayout, PixelRect)]) -> Vec<Vec<u8>> {
    let mut pool = SCRATCH_TILE_POOL.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
    let mut out = Vec::with_capacity(plans.len());
    for &(_, _, rect) in plans {
        let need = rect.width() * rect.height() * 4;
        let mut buf = pool.pop().unwrap_or_default();
        if buf.len() < need {
            buf.resize(need, 0);
        } else {
            buf.truncate(need);
        }
        out.push(buf);
    }
    if !pool.is_empty() {
        SCRATCH_TILE_POOL.with(|cell| {
            let mut slot = cell.borrow_mut();
            for b in pool {
                if slot.len() < MAX_TILE_POOL_SLOTS && b.capacity() <= MAX_TILE_POOL_SLOT_BYTES {
                    slot.push(b);
                }
            }
        });
    }
    out
}

fn return_tile_buffers(bufs: Vec<Vec<u8>>) {
    SCRATCH_TILE_POOL.with(|cell| {
        let mut slot = cell.borrow_mut();
        for b in bufs {
            if slot.len() < MAX_TILE_POOL_SLOTS && b.capacity() <= MAX_TILE_POOL_SLOT_BYTES {
                slot.push(b);
            }
        }
    });
}

struct ScratchPixmapGuard {
    pixmap: Option<Pixmap>,
}

impl ScratchPixmapGuard {
    fn acquire(width: u32, height: u32) -> Option<Self> {
        let size = IntSize::from_wh(width, height)?;
        let len = (width as usize)
            .checked_mul(height as usize)?
            .checked_mul(4)?;
        let mut buf = SCRATCH_AXES_PIXMAP.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        if buf.len() >= len {
            buf.truncate(len);
        } else {
            buf.resize(len, 0);
        }
        let pixmap = Pixmap::from_vec(buf, size)?;
        Some(Self {
            pixmap: Some(pixmap),
        })
    }

    #[inline]
    fn as_mut(&mut self) -> Option<&mut Pixmap> {
        self.pixmap.as_mut()
    }
}

impl Drop for ScratchPixmapGuard {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }
        if let Some(pixmap) = self.pixmap.take() {
            let buf = pixmap.take();
            if buf.capacity() <= MAX_PARALLEL_SCRATCH_PIXMAP_BYTES {
                SCRATCH_AXES_PIXMAP.with(|cell| {
                    let mut slot = cell.borrow_mut();
                    if buf.capacity() >= slot.capacity() {
                        *slot = buf;
                    }
                });
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct PixelRect {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

impl PixelRect {
    #[inline]
    fn width(self) -> usize {
        self.x1.saturating_sub(self.x0) as usize
    }

    #[inline]
    fn height(self) -> usize {
        self.y1.saturating_sub(self.y0) as usize
    }

    #[inline]
    fn disjoint(self, other: Self) -> bool {
        self.x1 <= other.x0 || other.x1 <= self.x0 || self.y1 <= other.y0 || other.y1 <= self.y0
    }
}

struct PxBounds {
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
}

impl PxBounds {
    fn from_pt_rect(rect_pt: [f64; 4], scale_xy: (f64, f64), pad_px: f64) -> Self {
        let [x0, y0, x1, y1] = rect_pt;
        let (sx, sy) = scale_xy;
        let ax0 = x0 * sx;
        let ax1 = x1 * sx;
        let ay0 = y0 * sy;
        let ay1 = y1 * sy;
        Self {
            min_x: ax0.min(ax1) - pad_px,
            min_y: ay0.min(ay1) - pad_px,
            max_x: ax0.max(ax1) + pad_px,
            max_y: ay0.max(ay1) + pad_px,
        }
    }

    #[inline]
    fn expand_pt_rect(&mut self, rect_pt: [f64; 4], scale_xy: (f64, f64), pad_px: f64) {
        let [x0, y0, x1, y1] = rect_pt;
        let (sx, sy) = scale_xy;
        let ax0 = x0 * sx;
        let ax1 = x1 * sx;
        let ay0 = y0 * sy;
        let ay1 = y1 * sy;
        self.min_x = self.min_x.min(ax0.min(ax1) - pad_px);
        self.min_y = self.min_y.min(ay0.min(ay1) - pad_px);
        self.max_x = self.max_x.max(ax0.max(ax1) + pad_px);
        self.max_y = self.max_y.max(ay0.max(ay1) + pad_px);
    }

    fn clamp_to_canvas(&self, width: u32, height: u32) -> Option<PixelRect> {
        if !self.min_x.is_finite()
            || !self.min_y.is_finite()
            || !self.max_x.is_finite()
            || !self.max_y.is_finite()
        {
            return None;
        }
        let x0 = (self.min_x.floor() as i64).clamp(0, width as i64) as u32;
        let y0 = (self.min_y.floor() as i64).clamp(0, height as i64) as u32;
        let x1 = (self.max_x.ceil() as i64).clamp(x0 as i64, width as i64) as u32;
        let y1 = (self.max_y.ceil() as i64).clamp(y0 as i64, height as i64) as u32;
        Some(PixelRect { x0, y0, x1, y1 })
    }
}

fn has_bbox_annotation(ax: &AxesSpec) -> bool {
    if ax
        .annotations
        .iter()
        .any(|a| a.bbox_facecolor.is_some() || a.bbox_edgecolor.is_some())
    {
        return true;
    }
    if ax.twin_x.as_deref().is_some_and(has_bbox_annotation)
        || ax.twin_y.as_deref().is_some_and(has_bbox_annotation)
    {
        return true;
    }
    ax.extra_twins.iter().any(has_bbox_annotation)
}

fn compute_cartesian_axes_draw_rect(
    ax: &AxesSpec,
    al: &AxesLayout,
    ctx: &RenderCtx<'_>,
    canvas_w: u32,
    canvas_h: u32,
) -> Option<PixelRect> {
    if !matches!(ax.projection, AxesProjection::Cartesian2D) {
        return None;
    }
    if al.title_bbox || al.abc_bbox || has_bbox_annotation(ax) {
        return None;
    }

    let pb = al.plot_box;
    let scale_xy = (ctx.sx, ctx.sy);
    let scale = f64::from(ctx.scale);
    let mut bounds = PxBounds::from_pt_rect(
        [pb.x, pb.y, pb.right(), pb.bottom()],
        scale_xy,
        BOUND_AA_PAD_PX,
    );

    let mapper = DirectMapper::new(
        pb,
        (al.x_bounds, al.y_bounds),
        (&ax.config.xscale, &ax.config.yscale),
        (ax.config.invert_x, ax.config.invert_y),
        &ax.config.color_norm,
        scale_xy,
    );
    let g = spines::resolve_spine_geometry(ax, al, &mapper, ctx.theme);

    // 1. Host spines (LineCap::Square extends 0.5 * lw in both axes)
    let left_x = if g.y_spine_centered && !g.has_left_offset {
        g.y_spine_x
    } else {
        g.left_spine_x
    };
    let bot_y = if g.x_spine_centered && !g.has_bottom_offset {
        g.x_spine_y
    } else {
        g.bottom_spine_y
    };
    if g.spines.left && g.lw_left > 0.0 {
        bounds.expand_pt_rect(
            [left_x, g.sy0, left_x, g.sy1],
            scale_xy,
            0.5 * g.lw_left * scale + BOUND_AA_PAD_PX,
        );
    }
    if g.draw_right && g.lw_right > 0.0 {
        bounds.expand_pt_rect(
            [g.right_spine_x, g.sy0, g.right_spine_x, g.sy1],
            scale_xy,
            0.5 * g.lw_right * scale + BOUND_AA_PAD_PX,
        );
    }
    if g.spines.bottom && g.lw_bottom > 0.0 {
        bounds.expand_pt_rect(
            [g.sx0, bot_y, g.sx1, bot_y],
            scale_xy,
            0.5 * g.lw_bottom * scale + BOUND_AA_PAD_PX,
        );
    }
    if g.draw_top && g.lw_top > 0.0 {
        bounds.expand_pt_rect(
            [g.sx0, g.top_spine_y, g.sx1, g.top_spine_y],
            scale_xy,
            0.5 * g.lw_top * scale + BOUND_AA_PAD_PX,
        );
    }

    // 2. Host major & minor ticks
    let xm = resolve_axis_tick_metrics(
        AxisTickMetricsInput {
            tick_dir: al.tick_dir_x,
            tick_loc: al.xtick_loc,
            major_len_pt: al.xtick_len_pt,
            major_width_pt: al.xtick_width_pt,
            minor_len_pt: al.xtick_minor_len_pt,
            label_size_pt: al.tick_label_size_x,
            label_weight: al.tick_label_weight_x,
            axis_span_pt: pb.width,
        },
        &[],
        &[],
        ctx.theme,
    );
    let (x_ticks_bot, x_ticks_top) = resolve_x_tick_sides(al.x_tick_loc, al.xtick_loc);
    let x_bot_y = if al.x_tick_loc.is_none() && g.x_spine_centered && !g.has_bottom_offset {
        g.x_spine_y
    } else {
        g.bottom_spine_y
    };
    let max_x_len = xm.major_len.max(xm.minor_len);
    let x_pad = 0.5 * xm.major_w.max(xm.minor_w) * scale + BOUND_AA_PAD_PX;
    if x_ticks_bot && max_x_len > 0.0 {
        let (a, b) = tick_endpoints(x_bot_y, max_x_len, xm.dir, true);
        bounds.expand_pt_rect([g.sx0 - 0.5, a, g.sx1 + 0.5, b], scale_xy, x_pad);
    }
    if x_ticks_top && max_x_len > 0.0 {
        let (a, b) = tick_endpoints(g.top_spine_y, max_x_len, xm.dir, false);
        bounds.expand_pt_rect([g.sx0 - 0.5, a, g.sx1 + 0.5, b], scale_xy, x_pad);
    }

    let ym = resolve_axis_tick_metrics(
        AxisTickMetricsInput {
            tick_dir: al.tick_dir_y,
            tick_loc: al.ytick_loc,
            major_len_pt: al.ytick_len_pt,
            major_width_pt: al.ytick_width_pt,
            minor_len_pt: al.ytick_minor_len_pt,
            label_size_pt: al.tick_label_size_y,
            label_weight: al.tick_label_weight_y,
            axis_span_pt: pb.height,
        },
        &[],
        &[],
        ctx.theme,
    );
    let (y_ticks_left, y_ticks_right) = resolve_y_tick_sides(al.y_tick_loc, al.ytick_loc);
    let y_left_x = if al.y_tick_loc.is_none() && g.y_spine_centered && !g.has_left_offset {
        g.y_spine_x
    } else {
        g.left_spine_x
    };
    let max_y_len = ym.major_len.max(ym.minor_len);
    let y_pad = 0.5 * ym.major_w.max(ym.minor_w) * scale + BOUND_AA_PAD_PX;
    if y_ticks_left && max_y_len > 0.0 {
        let (a, b) = tick_endpoints(y_left_x, max_y_len, ym.dir, false);
        bounds.expand_pt_rect([a, g.sy0 - 0.5, b, g.sy1 + 0.5], scale_xy, y_pad);
    }
    if y_ticks_right && max_y_len > 0.0 {
        let (a, b) = tick_endpoints(g.right_spine_x, max_y_len, ym.dir, true);
        bounds.expand_pt_rect([a, g.sy0 - 0.5, b, g.sy1 + 0.5], scale_xy, y_pad);
    }

    // 3. Twin spines & ticks
    let host_spines = HostSpinesDrawn {
        left: g.spines.left,
        right: g.draw_right,
        top: g.draw_top,
        bottom: g.spines.bottom,
    };
    let pb_disp = DisplayRect::new(pb.x, pb.y, pb.width, pb.height);
    let expand_twin = |bounds: &mut PxBounds,
                       twin: &AxesSpec,
                       tl: &plotato_layout::TwinAxisLayout,
                       kind: TwinKind| {
        let r = resolve_twin_chrome(
            pb_disp,
            twin,
            kind,
            tl.side,
            tl.spine_pos_pt,
            host_spines,
            ctx.theme,
        );
        let max_len = r.major_len.max(r.minor_len);
        let pad =
            0.5 * ctx.theme.axes_linewidth.max(r.major_w).max(r.minor_w) * scale + BOUND_AA_PAD_PX;
        let (a, b) = tick_endpoints(r.spine_pos, max_len, r.tick_dir, r.positive_outward);
        match kind {
            TwinKind::TwinX => {
                bounds.expand_pt_rect(
                    [
                        a.min(r.spine_pos),
                        pb.y - 0.5,
                        b.max(r.spine_pos),
                        pb.bottom() + 0.5,
                    ],
                    scale_xy,
                    pad,
                );
            }
            TwinKind::TwinY => {
                bounds.expand_pt_rect(
                    [
                        pb.x - 0.5,
                        a.min(r.spine_pos),
                        pb.right() + 0.5,
                        b.max(r.spine_pos),
                    ],
                    scale_xy,
                    pad,
                );
            }
        }
    };
    if let (Some(tx), Some(tl)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        expand_twin(&mut bounds, tx, tl, TwinKind::TwinX);
    }
    if let (Some(ty), Some(tl)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        expand_twin(&mut bounds, ty, tl, TwinKind::TwinY);
    }
    for (twin, tl) in ax.extra_twins.iter().zip(al.extra_twins.iter()) {
        let kind = tl.kind.or(twin.twin_kind).unwrap_or(TwinKind::TwinX);
        expand_twin(&mut bounds, twin, tl, kind);
    }

    bounds.clamp_to_canvas(canvas_w, canvas_h)
}

fn fill_pixmap_rect(pixmap: &mut Pixmap, rect: PixelRect, px: [u8; 4]) {
    let w = pixmap.width() as usize;
    let rw = rect.width();
    if rw == 0 || rect.height() == 0 {
        return;
    }
    let data = pixmap.data_mut();
    let uniform = px[0] == px[1] && px[1] == px[2] && px[2] == px[3];
    let x0_b = (rect.x0 as usize) * 4;
    let x1_b = (rect.x1 as usize) * 4;
    for y in (rect.y0 as usize)..(rect.y1 as usize) {
        let row_base = y * w * 4;
        let dst = &mut data[row_base + x0_b..row_base + x1_b];
        if uniform {
            dst.fill(px[0]);
        } else {
            for chunk in dst.as_chunks_mut::<4>().0 {
                *chunk = px;
            }
        }
    }
}

fn extract_pixmap_rect_into(pixmap: &Pixmap, rect: PixelRect, out: &mut [u8]) {
    let w = pixmap.width() as usize;
    let rw = rect.width();
    let rh = rect.height();
    let row_bytes = rw * 4;
    if row_bytes == 0 || rh == 0 {
        return;
    }
    let src = pixmap.data();
    let x0_b = (rect.x0 as usize) * 4;
    for (row_i, y) in ((rect.y0 as usize)..(rect.y1 as usize)).enumerate() {
        let src_off = y * w * 4 + x0_b;
        let dst_off = row_i * row_bytes;
        out[dst_off..dst_off + row_bytes].copy_from_slice(&src[src_off..src_off + row_bytes]);
    }
}

fn blit_tile_into_pixmap(pixmap: &mut Pixmap, rect: PixelRect, tile: &[u8]) {
    let w = pixmap.width() as usize;
    let rw = rect.width();
    let rh = rect.height();
    let row_bytes = rw * 4;
    if row_bytes == 0 || rh == 0 {
        return;
    }
    let dst = pixmap.data_mut();
    let x0_b = (rect.x0 as usize) * 4;
    for (row_i, y) in ((rect.y0 as usize)..(rect.y1 as usize)).enumerate() {
        let src_off = row_i * row_bytes;
        let dst_off = y * w * 4 + x0_b;
        dst[dst_off..dst_off + row_bytes].copy_from_slice(&tile[src_off..src_off + row_bytes]);
    }
}

fn premul_bg_pixel(fig_bg: Color) -> [u8; 4] {
    if fig_bg.a <= 0.0 {
        return [0, 0, 0, 0];
    }
    let pm = to_skia_color(fig_bg, 1.0).to_color_u8().premultiply();
    [pm.red(), pm.green(), pm.blue(), pm.alpha()]
}

/// Attempt to render all axes in `layout_axes` concurrently across Rayon worker threads.
///
/// Returns:
/// - `Ok(true)` if all axes were eligible, disjoint, and rendered in parallel onto `pixmap`.
/// - `Ok(false)` if the figure is not eligible (e.g. `< 2` axes, overlapping draw rects,
///   non-Cartesian projection, bbox flush, or canvas exceeds scratch cap) so the caller should
///   run the exact sequential loop.
/// - `Err(e)` if an axis renderer returned an error.
pub(in crate::cpu_direct) fn try_render_axes_parallel(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    spec: &FigureSpec,
    layout_axes: &[AxesLayout],
    fig_bg: Color,
    ctx: &RenderCtx<'_>,
) -> Result<bool, WgpuError> {
    if layout_axes.len() < 2 {
        return Ok(false);
    }
    let width = pixmap.width();
    let height = pixmap.height();
    let Some(canvas_bytes) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
    else {
        return Ok(false);
    };
    if canvas_bytes > MAX_PARALLEL_SCRATCH_PIXMAP_BYTES {
        return Ok(false);
    }

    let mut plans: Vec<(&AxesSpec, &AxesLayout, PixelRect)> = Vec::with_capacity(layout_axes.len());
    for al in layout_axes {
        let Some(ax) = spec.axes_ref(al.axes_id) else {
            return Ok(false);
        };
        let Some(rect) = compute_cartesian_axes_draw_rect(ax, al, ctx, width, height) else {
            return Ok(false);
        };
        plans.push((ax, al, rect));
    }

    // Strict pairwise disjointness guarantee: zero pixel overlap between any two axes.
    for i in 0..plans.len() {
        let ri = plans[i].2;
        for plan_j in &plans[(i + 1)..] {
            if !ri.disjoint(plan_j.2) {
                return Ok(false);
            }
        }
    }

    let bg_px = premul_bg_pixel(fig_bg);
    let active_text_mode = crate::text::active_wgpu_text_mode();
    let mut tile_bufs = take_tile_buffers(&plans);

    let n_workers = plans.len().clamp(1, MAX_AXES_WORKERS);
    let chunk_size = plans.len().div_ceil(n_workers);

    let chunked_labels: Result<Vec<Vec<Vec<TextLabel>>>, WgpuError> = plans
        .par_chunks(chunk_size)
        .zip(tile_bufs.par_chunks_mut(chunk_size))
        .map(|(plan_chunk, tile_chunk)| {
            let _mode_guard = crate::text::ActiveWgpuTextModeGuard::set(active_text_mode);
            let mut pm_guard = ScratchPixmapGuard::acquire(width, height).ok_or_else(|| {
                WgpuError::CpuRaster(format!(
                    "failed to allocate {width}x{height} parallel scratch pixmap"
                ))
            })?;
            let Some(local_pm) = pm_guard.as_mut() else {
                return Err(WgpuError::CpuRaster(format!(
                    "failed to acquire {width}x{height} parallel scratch pixmap"
                )));
            };
            let mut mask_guard = ScratchMaskGuard::acquire(width, height).ok_or_else(|| {
                WgpuError::CpuRaster(format!(
                    "failed to allocate {width}x{height} parallel scratch clip mask"
                ))
            })?;
            let Some(local_mask) = mask_guard.as_mut() else {
                return Err(WgpuError::CpuRaster(format!(
                    "failed to acquire {width}x{height} parallel scratch clip mask"
                )));
            };

            let mut out = Vec::with_capacity(plan_chunk.len());
            for (&(ax, al, rect), tile_buf) in plan_chunk.iter().zip(tile_chunk.iter_mut()) {
                fill_pixmap_rect(local_pm, rect, bg_px);
                let mut local_labels = Vec::with_capacity(24);
                if let Err(err) =
                    render_axes_direct(local_pm, local_mask, &mut local_labels, spec, ax, al, ctx)
                {
                    local_mask.data_mut().fill(0);
                    return Err(err);
                }
                extract_pixmap_rect_into(local_pm, rect, tile_buf);
                out.push(local_labels);
            }
            Ok(out)
        })
        .collect();

    let chunked_labels = match chunked_labels {
        Ok(v) => v,
        Err(err) => {
            return_tile_buffers(tile_bufs);
            return Err(err);
        }
    };
    for ((&(_, _, rect), tile_buf), local_labels) in plans
        .iter()
        .zip(tile_bufs.iter())
        .zip(chunked_labels.into_iter().flatten())
    {
        blit_tile_into_pixmap(pixmap, rect, tile_buf);
        labels.extend(local_labels);
    }
    return_tile_buffers(tile_bufs);

    Ok(true)
}
