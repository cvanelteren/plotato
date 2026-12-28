//! Parallel horizontal-strip direct rasterizer for dense filled contour bands.
//!
//! Accumulates band polygons into flat reusable vertex/range arenas (`ContourBandCollector` for
//! single-band callers such as Geo contours, and `ContourBandBatch` for multi-band Cartesian
//! `contourf`), then:
//! - Pre-bins polygon indices into horizontal strips once in `O(N)` instead of scanning all
//!   polygons per strip (reusing thread-local CSR scratch buffers).
//! - Rasterizes `FillRule::Winding` polygons directly via a bit-identical `4x` supersampled
//!   straight-line scanline filler (`scan_fill`) with compact 20-byte edges, O(E) `first_y`
//!   bucket binning, flat L1-resident coverage rows, fast opaque interior writes, and zero
//!   `PathBuilder`/`Path`/`Mask` heap allocations.
//! - Rasterizes sub-pixel anti-aliasing seam strokes (`width <= 1.0 px`) directly via a
//!   bit-identical scalar hairline AA DDA (`hairline`) directly in-place on each strip with zero
//!   full-pixmap snapshot copies, zero scratch strip allocations, and zero margin overdraw.
//! - Falls back seamlessly to `tiny-skia` for oversized (`> 8191 px`) targets or thick
//!   (`> 1.0 px`) seam strokes while maintaining 100% bit-identical output.

mod clip;
mod hairline;
mod scan_fill;

use std::cell::RefCell;

use plotato_style::Color;
use resvg::tiny_skia::{FillRule, LineJoin, Mask, PathBuilder, Pixmap, Stroke, Transform};

use super::primitives::solid_paint;
use hairline::{HairlineColor, StripHairlineParams, StripHairlineTarget};
use scan_fill::{FillColor, StripFillParams, fill_band_strip};

#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_POLY_THRESHOLD: usize = 256;
#[cfg(not(target_arch = "wasm32"))]
const MIN_STRIP_ROWS: usize = 12;
#[cfg(not(target_arch = "wasm32"))]
const MAX_STRIPS: usize = 32;
const DRAW_TILER_MAX_DIM: usize = 8191;
const DIRECT_COORD_LIMIT: f32 = 8190.0;
const NEARLY_ZERO_SPAN: f32 = 1.0 / 4096.0;
const MAX_BATCH_COORDS_REUSE: usize = 512 * 1024;
const MAX_BATCH_POLYS_REUSE: usize = 128 * 1024;
#[cfg(not(target_arch = "wasm32"))]
const MAX_BIN_POLYS_REUSE: usize = 256 * 1024;

type BatchPoolTuple = (
    Vec<(f32, f32)>,
    Vec<(u32, u32, f32, f32)>,
    Vec<ContourBandDesc>,
);

thread_local! {
    static BATCH_POOL: RefCell<BatchPoolTuple> =
        const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

#[cfg(not(target_arch = "wasm32"))]
struct BinScratch {
    counts: Vec<u32>,
    offsets: Vec<usize>,
    write_pos: Vec<usize>,
    binned_polys: Vec<u32>,
}

#[cfg(not(target_arch = "wasm32"))]
impl BinScratch {
    const fn new() -> Self {
        Self {
            counts: Vec::new(),
            offsets: Vec::new(),
            write_pos: Vec::new(),
            binned_polys: Vec::new(),
        }
    }

    fn shrink_if_oversized(&mut self) {
        if self.binned_polys.capacity() > MAX_BIN_POLYS_REUSE {
            self.binned_polys = Vec::new();
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
thread_local! {
    static BIN_SCRATCH: RefCell<BinScratch> = const { RefCell::new(BinScratch::new()) };
}

#[inline]
fn can_use_direct_hairline(seam_width: f32, img_w: usize, img_h: usize) -> bool {
    (0.0..=1.0).contains(&seam_width) && img_w <= DRAW_TILER_MAX_DIM && img_h <= DRAW_TILER_MAX_DIM
}

#[inline]
fn can_use_direct_scan_fill(band: &ContourBandDesc, img_w: usize, img_h: usize) -> bool {
    img_w > 0
        && img_h > 0
        && img_w <= DRAW_TILER_MAX_DIM
        && img_h <= DRAW_TILER_MAX_DIM
        && band.min_x.is_finite()
        && band.max_x.is_finite()
        && band.min_y.is_finite()
        && band.max_y.is_finite()
        && band.min_x >= -DIRECT_COORD_LIMIT
        && band.max_x <= DIRECT_COORD_LIMIT
        && band.min_y >= -DIRECT_COORD_LIMIT
        && band.max_y <= DIRECT_COORD_LIMIT
        && (band.max_x - band.min_x) > NEARLY_ZERO_SPAN
        && (band.max_y - band.min_y) > NEARLY_ZERO_SPAN
}

/// Find the largest contiguous horizontal interval `[ox0, ox1)` where every pixel `(x, y)` with
/// `x in ox0..ox1` and `y in sy0..sy1` has `mask_data[y * img_w + x] == 255`.
#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn compute_strip_opaque_x(
    mask_data: &[u8],
    img_w: usize,
    sy0: usize,
    sy1: usize,
) -> (usize, usize) {
    if sy0 >= sy1 || img_w == 0 {
        return (0, 0);
    }
    let first_row = &mask_data[sy0 * img_w..(sy0 + 1) * img_w];
    let Some(mut ox0) = first_row.iter().position(|&b| b == 255) else {
        return (0, 0);
    };
    let mut ox1 = first_row
        .iter()
        .rposition(|&b| b == 255)
        .map_or(ox0, |p| p + 1);
    for y in sy0..sy1 {
        let row = &mask_data[y * img_w..(y + 1) * img_w];
        while ox0 < ox1 && row[ox0] != 255 {
            ox0 += 1;
        }
        while ox1 > ox0 && row[ox1 - 1] != 255 {
            ox1 -= 1;
        }
        if ox0 >= ox1 {
            return (0, 0);
        }
        if row[ox0..ox1].iter().any(|&b| b != 255) {
            return (0, 0);
        }
    }
    (ox0, ox1)
}

fn build_raw_path(
    coords: &[(f32, f32)],
    polys: &[(u32, u32, f32, f32)],
    start: usize,
    end: usize,
) -> Option<resvg::tiny_skia::Path> {
    if start >= end {
        return None;
    }
    let mut pb = PathBuilder::new();
    for &(ps, plen, _, _) in &polys[start..end] {
        let slice = &coords[ps as usize..ps as usize + plen as usize];
        pb.move_to(slice[0].0, slice[0].1);
        for &(x, y) in &slice[1..] {
            pb.line_to(x, y);
        }
        pb.close();
    }
    pb.finish()
}

/// Flat reusable accumulator for polygons in one filled contour band.
pub(in crate::cpu_direct) struct ContourBandCollector {
    coords: Vec<(f32, f32)>,
    polys: Vec<(u32, u32, f32, f32)>,
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
}

impl ContourBandCollector {
    pub(in crate::cpu_direct) fn new() -> Self {
        Self {
            coords: Vec::new(),
            polys: Vec::new(),
            min_x: f32::INFINITY,
            max_x: f32::NEG_INFINITY,
            min_y: f32::INFINITY,
            max_y: f32::NEG_INFINITY,
        }
    }

    #[inline]
    pub(in crate::cpu_direct) fn is_empty(&self) -> bool {
        self.polys.is_empty()
    }

    #[cfg(test)]
    #[inline]
    pub(in crate::cpu_direct) fn push_poly_f32(&mut self, pts: &[(f32, f32)]) {
        if pts.len() < 3 {
            return;
        }
        let start = self.coords.len() as u32;
        let mut p_min_x = f32::INFINITY;
        let mut p_max_x = f32::NEG_INFINITY;
        let mut p_min_y = f32::INFINITY;
        let mut p_max_y = f32::NEG_INFINITY;
        for &(x, y) in pts {
            p_min_x = p_min_x.min(x);
            p_max_x = p_max_x.max(x);
            p_min_y = p_min_y.min(y);
            p_max_y = p_max_y.max(y);
            self.coords.push((x, y));
        }
        self.min_x = self.min_x.min(p_min_x);
        self.max_x = self.max_x.max(p_max_x);
        self.min_y = self.min_y.min(p_min_y);
        self.max_y = self.max_y.max(p_max_y);
        self.polys.push((start, pts.len() as u32, p_min_y, p_max_y));
    }

    #[inline]
    pub(in crate::cpu_direct) fn push_poly_f64(&mut self, pts: &[[f64; 2]]) {
        if pts.len() < 3 {
            return;
        }
        let start = self.coords.len() as u32;
        let mut p_min_x = f32::INFINITY;
        let mut p_max_x = f32::NEG_INFINITY;
        let mut p_min_y = f32::INFINITY;
        let mut p_max_y = f32::NEG_INFINITY;
        for &[x, y] in pts {
            let fx = x as f32;
            let fy = y as f32;
            p_min_x = p_min_x.min(fx);
            p_max_x = p_max_x.max(fx);
            p_min_y = p_min_y.min(fy);
            p_max_y = p_max_y.max(fy);
            self.coords.push((fx, fy));
        }
        self.min_x = self.min_x.min(p_min_x);
        self.max_x = self.max_x.max(p_max_x);
        self.min_y = self.min_y.min(p_min_y);
        self.max_y = self.max_y.max(p_max_y);
        self.polys.push((start, pts.len() as u32, p_min_y, p_max_y));
    }

    /// Rasterize all accumulated polygons onto `pixmap` clipped by `clip_mask`.
    /// When `seam_stroke_width` is `Some(w)`, also strokes the band path with round joins
    /// to eliminate subpixel anti-aliasing seams between adjacent opaque contour triangles.
    pub(in crate::cpu_direct) fn rasterize(
        &self,
        pixmap: &mut Pixmap,
        clip_mask: &Mask,
        col: Color,
        alpha: f32,
        seam_stroke_width: Option<f32>,
    ) {
        if self.polys.is_empty() {
            return;
        }
        let band = ContourBandDesc {
            poly_start: 0,
            poly_end: self.polys.len() as u32,
            min_x: self.min_x,
            max_x: self.max_x,
            min_y: self.min_y,
            max_y: self.max_y,
            col,
            alpha,
            seam_stroke_width,
        };
        rasterize_bands_slice(
            &self.coords,
            &self.polys,
            &[band],
            self.min_y,
            self.max_y,
            pixmap,
            clip_mask,
        );
    }

    #[cfg(test)]
    fn rasterize_sequential_reference(
        &self,
        pixmap: &mut Pixmap,
        clip_mask: &Mask,
        col: Color,
        alpha: f32,
        seam_stroke_width: Option<f32>,
    ) {
        let Some(path) = build_raw_path(&self.coords, &self.polys, 0, self.polys.len()) else {
            return;
        };
        let paint = solid_paint(col, alpha, true);
        pixmap.fill_path(
            &path,
            &paint,
            FillRule::Winding,
            Transform::identity(),
            Some(clip_mask),
        );
        if let Some(width) = seam_stroke_width {
            let st = Stroke {
                width,
                line_join: LineJoin::Round,
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &paint, &st, Transform::identity(), Some(clip_mask));
        }
    }
}

#[derive(Clone, Copy)]
struct ContourBandDesc {
    poly_start: u32,
    poly_end: u32,
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
    col: Color,
    alpha: f32,
    seam_stroke_width: Option<f32>,
}

/// Multi-band flat arena accumulator for Cartesian `contourf` series.
///
/// Reuses thread-local vertex/polygon arena storage across series and defers all bands of a
/// filled contour into a single parallel horizontal-strip pass so every strip renders all bands
/// in L2-resident in-place memory with one synchronization barrier.
pub(in crate::cpu_direct) struct ContourBandBatch {
    coords: Vec<(f32, f32)>,
    polys: Vec<(u32, u32, f32, f32)>,
    bands: Vec<ContourBandDesc>,
    cur_poly_start: u32,
    cur_min_x: f32,
    cur_max_x: f32,
    cur_min_y: f32,
    cur_max_y: f32,
    global_min_y: f32,
    global_max_y: f32,
}

impl ContourBandBatch {
    pub(in crate::cpu_direct) fn new() -> Self {
        let (mut coords, mut polys, mut bands) = BATCH_POOL.with(|cell| {
            let mut slot = cell.borrow_mut();
            (
                std::mem::take(&mut slot.0),
                std::mem::take(&mut slot.1),
                std::mem::take(&mut slot.2),
            )
        });
        coords.clear();
        polys.clear();
        bands.clear();
        Self {
            coords,
            polys,
            bands,
            cur_poly_start: 0,
            cur_min_x: f32::INFINITY,
            cur_max_x: f32::NEG_INFINITY,
            cur_min_y: f32::INFINITY,
            cur_max_y: f32::NEG_INFINITY,
            global_min_y: f32::INFINITY,
            global_max_y: f32::NEG_INFINITY,
        }
    }

    #[inline]
    pub(in crate::cpu_direct) fn has_pending(&self) -> bool {
        !self.bands.is_empty()
    }

    #[inline]
    pub(in crate::cpu_direct) fn clear(&mut self) {
        self.coords.clear();
        self.polys.clear();
        self.bands.clear();
        self.cur_poly_start = 0;
        self.cur_min_x = f32::INFINITY;
        self.cur_max_x = f32::NEG_INFINITY;
        self.cur_min_y = f32::INFINITY;
        self.cur_max_y = f32::NEG_INFINITY;
        self.global_min_y = f32::INFINITY;
        self.global_max_y = f32::NEG_INFINITY;
    }

    #[inline]
    pub(in crate::cpu_direct) fn begin_band(&mut self) {
        self.cur_poly_start = self.polys.len() as u32;
        self.cur_min_x = f32::INFINITY;
        self.cur_max_x = f32::NEG_INFINITY;
        self.cur_min_y = f32::INFINITY;
        self.cur_max_y = f32::NEG_INFINITY;
    }

    #[inline]
    pub(in crate::cpu_direct) fn push_poly_f32(&mut self, pts: &[(f32, f32)]) {
        if pts.len() < 3 {
            return;
        }
        let start = self.coords.len() as u32;
        let mut p_min_x = f32::INFINITY;
        let mut p_max_x = f32::NEG_INFINITY;
        let mut p_min_y = f32::INFINITY;
        let mut p_max_y = f32::NEG_INFINITY;
        for &(x, y) in pts {
            p_min_x = p_min_x.min(x);
            p_max_x = p_max_x.max(x);
            p_min_y = p_min_y.min(y);
            p_max_y = p_max_y.max(y);
            self.coords.push((x, y));
        }
        self.cur_min_x = self.cur_min_x.min(p_min_x);
        self.cur_max_x = self.cur_max_x.max(p_max_x);
        self.cur_min_y = self.cur_min_y.min(p_min_y);
        self.cur_max_y = self.cur_max_y.max(p_max_y);
        self.polys.push((start, pts.len() as u32, p_min_y, p_max_y));
    }

    #[inline]
    pub(in crate::cpu_direct) fn end_band(
        &mut self,
        col: Color,
        alpha: f32,
        seam_stroke_width: Option<f32>,
    ) {
        let poly_end = self.polys.len() as u32;
        if poly_end <= self.cur_poly_start {
            return;
        }
        self.global_min_y = self.global_min_y.min(self.cur_min_y);
        self.global_max_y = self.global_max_y.max(self.cur_max_y);
        self.bands.push(ContourBandDesc {
            poly_start: self.cur_poly_start,
            poly_end,
            min_x: self.cur_min_x,
            max_x: self.cur_max_x,
            min_y: self.cur_min_y,
            max_y: self.cur_max_y,
            col,
            alpha,
            seam_stroke_width,
        });
        self.cur_poly_start = poly_end;
    }

    pub(in crate::cpu_direct) fn flush(&mut self, pixmap: &mut Pixmap, clip_mask: &Mask) {
        if self.bands.is_empty() {
            return;
        }
        rasterize_bands_slice(
            &self.coords,
            &self.polys,
            &self.bands,
            self.global_min_y,
            self.global_max_y,
            pixmap,
            clip_mask,
        );
        self.clear();
    }
}

impl Drop for ContourBandBatch {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }
        if self.coords.capacity() <= MAX_BATCH_COORDS_REUSE
            && self.polys.capacity() <= MAX_BATCH_POLYS_REUSE
        {
            let coords = std::mem::take(&mut self.coords);
            let polys = std::mem::take(&mut self.polys);
            let bands = std::mem::take(&mut self.bands);
            BATCH_POOL.with(|cell| {
                let mut slot = cell.borrow_mut();
                if coords.capacity() >= slot.0.capacity() {
                    slot.0 = coords;
                }
                if polys.capacity() >= slot.1.capacity() {
                    slot.1 = polys;
                }
                if bands.capacity() >= slot.2.capacity() {
                    slot.2 = bands;
                }
            });
        }
    }
}

fn rasterize_bands_slice(
    coords: &[(f32, f32)],
    polys: &[(u32, u32, f32, f32)],
    bands: &[ContourBandDesc],
    global_min_y: f32,
    global_max_y: f32,
    pixmap: &mut Pixmap,
    clip_mask: &Mask,
) {
    if bands.is_empty() || polys.is_empty() {
        return;
    }
    #[cfg(not(target_arch = "wasm32"))]
    if polys.len() >= PARALLEL_POLY_THRESHOLD
        && rasterize_bands_parallel(
            coords,
            polys,
            bands,
            global_min_y,
            global_max_y,
            pixmap,
            clip_mask,
        )
    {
        return;
    }
    #[cfg(target_arch = "wasm32")]
    let _ = (global_min_y, global_max_y);
    rasterize_bands_sequential(coords, polys, bands, pixmap, clip_mask);
}

fn rasterize_bands_sequential(
    coords: &[(f32, f32)],
    polys: &[(u32, u32, f32, f32)],
    bands: &[ContourBandDesc],
    pixmap: &mut Pixmap,
    clip_mask: &Mask,
) {
    let img_w = pixmap.width() as usize;
    let img_h = pixmap.height() as usize;
    let mask_data = clip_mask.data();
    let mut indices: Vec<u32> = Vec::new();

    for band in bands {
        let start = band.poly_start as usize;
        let end = band.poly_end as usize;
        if start >= end {
            continue;
        }
        let use_direct_fill = can_use_direct_scan_fill(band, img_w, img_h);
        let use_direct_stroke = band
            .seam_stroke_width
            .is_none_or(|w| can_use_direct_hairline(w, img_w, img_h));
        let contained = band.min_x.floor() >= 0.0
            && band.min_y.floor() >= 0.0
            && band.max_x.ceil() <= img_w as f32
            && band.max_y.ceil() <= img_h as f32;

        if use_direct_fill {
            indices.clear();
            indices.extend(start as u32..end as u32);
            if let Some(fcol) = FillColor::new(band.col, band.alpha) {
                let y0 = ((band.min_y - 2.0).floor() as isize).clamp(0, img_h as isize) as usize;
                let y1 = ((band.max_y + 2.0).ceil() as isize).clamp(y0 as isize, img_h as isize)
                    as usize;
                if y0 < y1 {
                    let row_bytes = img_w * 4;
                    let dst = &mut pixmap.data_mut()[y0 * row_bytes..y1 * row_bytes];
                    fill_band_strip(
                        coords,
                        polys,
                        &indices,
                        StripFillParams {
                            dst,
                            mask: mask_data,
                            img_w,
                            img_h,
                            sy0: y0,
                            sy1: y1,
                            color: fcol,
                            opaque_x: (0, 0),
                            band_contained_in_image: contained,
                        },
                    );
                }
            }
        } else if let Some(path) = build_raw_path(coords, polys, start, end) {
            let paint = solid_paint(band.col, band.alpha, true);
            pixmap.fill_path(
                &path,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                Some(clip_mask),
            );
        }

        if let Some(width) = band.seam_stroke_width {
            if use_direct_stroke {
                if let Some(hcol) = HairlineColor::new(band.col, band.alpha, width) {
                    let mut target = StripHairlineTarget::new(StripHairlineParams {
                        dst: pixmap.data_mut(),
                        mask: mask_data,
                        img_w,
                        img_h,
                        sy0: 0,
                        sy1: img_h,
                        color: hcol,
                        opaque_x: (0, 0),
                        band_contained_in_image: contained,
                    });
                    for &(ps, plen, _, _) in &polys[start..end] {
                        let slice = &coords[ps as usize..ps as usize + plen as usize];
                        target.stroke_closed_poly(slice);
                    }
                }
            } else if let Some(raw_path) = build_raw_path(coords, polys, start, end) {
                let paint = solid_paint(band.col, band.alpha, true);
                let st = Stroke {
                    width,
                    line_join: LineJoin::Round,
                    ..Stroke::default()
                };
                pixmap.stroke_path(
                    &raw_path,
                    &paint,
                    &st,
                    Transform::identity(),
                    Some(clip_mask),
                );
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn rasterize_bands_parallel(
    coords: &[(f32, f32)],
    polys: &[(u32, u32, f32, f32)],
    bands: &[ContourBandDesc],
    global_min_y: f32,
    global_max_y: f32,
    pixmap: &mut Pixmap,
    clip_mask: &Mask,
) -> bool {
    use rayon::prelude::*;

    let img_w = pixmap.width() as usize;
    let img_h = pixmap.height() as usize;
    if img_w == 0 || img_h < 2 * MIN_STRIP_ROWS {
        return false;
    }

    // Require direct scan-fill and direct hairline eligibility across all bands for the
    // fused zero-copy in-place parallel strip pass; otherwise use exact sequential fallback
    // (thick >1px seams at >205 DPI or >8K canvases).
    let all_direct = bands.iter().all(|b| {
        can_use_direct_scan_fill(b, img_w, img_h)
            && b.seam_stroke_width
                .is_none_or(|w| can_use_direct_hairline(w, img_w, img_h))
    });
    if !all_direct {
        return false;
    }

    let max_pad = bands.iter().fold(2.0_f32, |acc, b| {
        acc.max(b.seam_stroke_width.map_or(2.0, |w| w.ceil() + 2.0))
    });
    let y0 = ((global_min_y - max_pad).floor() as isize).clamp(0, img_h as isize) as usize;
    let y1 = ((global_max_y + max_pad).ceil() as isize).clamp(y0 as isize, img_h as isize) as usize;
    let active_h = y1.saturating_sub(y0);
    if active_h < 2 * MIN_STRIP_ROWS {
        return false;
    }

    let n_threads = rayon::current_num_threads().clamp(1, MAX_STRIPS);
    let target_strips = (n_threads * 2).min(MAX_STRIPS);
    let n_strips = (active_h / MIN_STRIP_ROWS).min(target_strips);
    if n_strips < 2 {
        return false;
    }
    let strip_rows = active_h.div_ceil(n_strips);
    let actual_strips = active_h.div_ceil(strip_rows);
    let n_bands = bands.len();
    let row_bytes = img_w * 4;
    let mask_data = clip_mask.data();

    let img_w_f = img_w as f32;
    let img_h_f = img_h as f32;
    let band_meta: Vec<(Option<FillColor>, Option<HairlineColor>, bool)> = bands
        .iter()
        .map(|b| {
            let fcol = FillColor::new(b.col, b.alpha);
            let hcol = b
                .seam_stroke_width
                .and_then(|w| HairlineColor::new(b.col, b.alpha, w));
            let contained = b.min_x.floor() >= 0.0
                && b.min_y.floor() >= 0.0
                && b.max_x.ceil() <= img_w_f
                && b.max_y.ceil() <= img_h_f;
            (fcol, hcol, contained)
        })
        .collect();

    BIN_SCRATCH.with(|cell| {
        let scratch = &mut *cell.borrow_mut();
        let n_buckets = actual_strips * n_bands;
        scratch.counts.clear();
        scratch.counts.resize(n_buckets, 0);

        let y0_f = y0 as f32;
        let inv_strip_rows = 1.0 / (strip_rows as f32);
        let last_strip = (actual_strips - 1) as isize;

        for (b_idx, band) in bands.iter().enumerate() {
            let pad = band.seam_stroke_width.map_or(2.0_f32, |w| w.ceil() + 2.0);
            for &(_, _, p_min_y, p_max_y) in
                &polys[band.poly_start as usize..band.poly_end as usize]
            {
                let s0 = (((p_min_y - pad) - y0_f) * inv_strip_rows).floor() as isize;
                let s1 = (((p_max_y + pad) - y0_f) * inv_strip_rows).floor() as isize;
                if s1 < 0 || s0 > last_strip {
                    continue;
                }
                let s0 = s0.clamp(0, last_strip) as usize;
                let s1 = s1.clamp(0, last_strip) as usize;
                for s in s0..=s1 {
                    scratch.counts[s * n_bands + b_idx] += 1;
                }
            }
        }

        scratch.offsets.clear();
        scratch.offsets.resize(n_buckets + 1, 0);
        let mut total_binned = 0usize;
        for i in 0..n_buckets {
            scratch.offsets[i] = total_binned;
            total_binned += scratch.counts[i] as usize;
        }
        scratch.offsets[n_buckets] = total_binned;
        if total_binned == 0 {
            return;
        }

        scratch.write_pos.clear();
        scratch
            .write_pos
            .extend_from_slice(&scratch.offsets[..n_buckets]);
        scratch.binned_polys.resize(total_binned, 0);
        for (b_idx, band) in bands.iter().enumerate() {
            let pad = band.seam_stroke_width.map_or(2.0_f32, |w| w.ceil() + 2.0);
            for (rel_idx, &(_, _, p_min_y, p_max_y)) in polys
                [band.poly_start as usize..band.poly_end as usize]
                .iter()
                .enumerate()
            {
                let pi = band.poly_start + rel_idx as u32;
                let s0 = (((p_min_y - pad) - y0_f) * inv_strip_rows).floor() as isize;
                let s1 = (((p_max_y + pad) - y0_f) * inv_strip_rows).floor() as isize;
                if s1 < 0 || s0 > last_strip {
                    continue;
                }
                let s0 = s0.clamp(0, last_strip) as usize;
                let s1 = s1.clamp(0, last_strip) as usize;
                for s in s0..=s1 {
                    let bucket = s * n_bands + b_idx;
                    let pos = scratch.write_pos[bucket];
                    scratch.binned_polys[pos] = pi;
                    scratch.write_pos[bucket] = pos + 1;
                }
            }
        }

        let offsets: &[usize] = &scratch.offsets;
        let binned_polys: &[u32] = &scratch.binned_polys[..total_binned];
        let active_pixels = &mut pixmap.data_mut()[y0 * row_bytes..y1 * row_bytes];
        active_pixels
            .par_chunks_mut(strip_rows * row_bytes)
            .enumerate()
            .for_each(|(strip_idx, dst_chunk)| {
                let sy0 = y0 + strip_idx * strip_rows;
                let sh = dst_chunk.len() / row_bytes;
                if sh == 0 {
                    return;
                }
                let sy1 = sy0 + sh;
                let strip_base = strip_idx * n_bands;
                if offsets[strip_base] == offsets[strip_base + n_bands] {
                    return;
                }

                let opaque_x = compute_strip_opaque_x(mask_data, img_w, sy0, sy1);

                for (b_idx, &(fcol, hcol, contained)) in band_meta.iter().enumerate() {
                    let bucket = strip_base + b_idx;
                    let o0 = offsets[bucket];
                    let o1 = offsets[bucket + 1];
                    if o0 == o1 {
                        continue;
                    }
                    let poly_slice = &binned_polys[o0..o1];

                    if let Some(color) = fcol {
                        fill_band_strip(
                            coords,
                            polys,
                            poly_slice,
                            StripFillParams {
                                dst: dst_chunk,
                                mask: mask_data,
                                img_w,
                                img_h,
                                sy0,
                                sy1,
                                color,
                                opaque_x,
                                band_contained_in_image: contained,
                            },
                        );
                    }

                    if let Some(color) = hcol {
                        let mut target = StripHairlineTarget::new(StripHairlineParams {
                            dst: dst_chunk,
                            mask: mask_data,
                            img_w,
                            img_h,
                            sy0,
                            sy1,
                            color,
                            opaque_x,
                            band_contained_in_image: contained,
                        });
                        for &pi in poly_slice {
                            let (ps, plen, _, _) = polys[pi as usize];
                            let slice = &coords[ps as usize..ps as usize + plen as usize];
                            target.stroke_closed_poly(slice);
                        }
                    }
                }
            });

        scratch.shrink_if_oversized();
    });

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use resvg::tiny_skia::Rect as SkiaRect;

    fn assert_pixmaps_bit_identical(pm_seq: &Pixmap, pm_par: &Pixmap, w: u32, label: &str) {
        let mut diff_px = 0usize;
        let mut max_ch_diff = 0u8;
        for (idx, (a, b)) in pm_seq
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .zip(pm_par.data().as_chunks::<4>().0.iter())
            .enumerate()
        {
            if a != b {
                let md = a
                    .iter()
                    .zip(b.iter())
                    .map(|(&x, &y)| x.abs_diff(y))
                    .max()
                    .unwrap_or(0);
                if diff_px < 5 {
                    eprintln!(
                        "{label} diff at ({}, {}): seq={a:?} par={b:?}",
                        idx % (w as usize),
                        idx / (w as usize)
                    );
                }
                diff_px += 1;
                max_ch_diff = max_ch_diff.max(md);
            }
        }
        assert_eq!(
            (diff_px, max_ch_diff),
            (0, 0),
            "{label}: rasterization drifted from sequential reference"
        );
    }

    #[test]
    fn parallel_contour_band_matches_sequential_bit_identically() {
        let (w, h) = (320u32, 240u32);
        let mut mask = Mask::new(w, h).unwrap();
        let clip_rect = SkiaRect::from_xywh(18.3, 14.7, 280.4, 205.2).unwrap();
        let clip_path = PathBuilder::from_rect(clip_rect);
        mask.fill_path(&clip_path, FillRule::Winding, true, Transform::identity());

        let mut collector = ContourBandCollector::new();
        for r in 0..24 {
            for c in 0..24 {
                let x0 = 15.0 + c as f32 * 12.1;
                let y0 = 12.0 + r as f32 * 9.2;
                let x1 = x0 + 12.1;
                let y1 = y0 + 9.2;
                collector.push_poly_f32(&[(x0, y0), (x1, y0), (x1, y1)]);
                collector.push_poly_f32(&[(x0, y0), (x1, y1), (x0, y1)]);
            }
        }
        assert!(collector.polys.len() >= 256);

        let col = Color::from_rgba8(0x2b, 0x5b, 0x84, 255);
        for seam in [
            None,
            Some(0.35_f32),
            Some(0.7291667_f32),
            Some(1.0_f32),
            Some(1.45_f32),
        ] {
            let mut pm_seq = Pixmap::new(w, h).unwrap();
            let mut pm_par = Pixmap::new(w, h).unwrap();
            pm_seq.fill(resvg::tiny_skia::Color::WHITE);
            pm_par.fill(resvg::tiny_skia::Color::WHITE);
            collector.rasterize_sequential_reference(&mut pm_seq, &mask, col, 1.0, seam);
            collector.rasterize(&mut pm_par, &mask, col, 1.0, seam);
            assert_pixmaps_bit_identical(&pm_seq, &pm_par, w, &format!("single seam={seam:?}"));
        }
    }

    #[test]
    fn multi_band_batch_matches_sequential_bit_identically() {
        let (w, h) = (360u32, 260u32);
        let mut mask = Mask::new(w, h).unwrap();
        let clip_rect = SkiaRect::from_xywh(22.4, 18.6, 315.2, 222.8).unwrap();
        let clip_path = PathBuilder::from_rect(clip_rect);
        mask.fill_path(&clip_path, FillRule::Winding, true, Transform::identity());

        let colors = [
            Color::from_rgba8(0x44, 0x01, 0x54, 255),
            Color::from_rgba8(0x31, 0x68, 0x8e, 255),
            Color::from_rgba8(0x35, 0xb7, 0x79, 255),
            Color::from_rgba8(0xfd, 0xe7, 0x25, 255),
        ];

        for (alpha, seam) in [
            (1.0_f32, None),
            (1.0_f32, Some(0.7291667_f32)),
            (0.65_f32, None),
        ] {
            let mut pm_seq = Pixmap::new(w, h).unwrap();
            let mut pm_batch = Pixmap::new(w, h).unwrap();
            pm_seq.fill(resvg::tiny_skia::Color::WHITE);
            pm_batch.fill(resvg::tiny_skia::Color::WHITE);

            let mut batch = ContourBandBatch::new();
            for (b_idx, &col) in colors.iter().enumerate() {
                let mut single = ContourBandCollector::new();
                batch.begin_band();
                for r in 0..20 {
                    for c in 0..20 {
                        if (r + c) % colors.len() != b_idx {
                            continue;
                        }
                        let x0 = 18.0 + c as f32 * 16.3;
                        let y0 = 14.0 + r as f32 * 11.7;
                        let x1 = x0 + 16.3;
                        let y1 = y0 + 11.7;
                        let t0 = [(x0, y0), (x1, y0), (x1, y1)];
                        let t1 = [(x0, y0), (x1, y1), (x0, y1)];
                        single.push_poly_f32(&t0);
                        single.push_poly_f32(&t1);
                        batch.push_poly_f32(&t0);
                        batch.push_poly_f32(&t1);
                    }
                }
                single.rasterize_sequential_reference(&mut pm_seq, &mask, col, alpha, seam);
                batch.end_band(col, alpha, seam);
            }
            batch.flush(&mut pm_batch, &mask);
            assert_pixmaps_bit_identical(
                &pm_seq,
                &pm_batch,
                w,
                &format!("batch alpha={alpha} seam={seam:?}"),
            );
        }
    }

    #[test]
    fn out_of_bounds_and_circular_mask_match_sequential_bit_identically() {
        let (w, h) = (280u32, 220u32);
        let mut mask = Mask::new(w, h).unwrap();
        let circle = PathBuilder::from_circle(140.2, 110.4, 96.7).unwrap();
        mask.fill_path(&circle, FillRule::Winding, true, Transform::identity());

        let mut collector = ContourBandCollector::new();
        // Deliberately extend polygons outside all 4 image boundaries to exercise clipping paths.
        for r in 0..22 {
            for c in 0..22 {
                let x0 = -24.5 + c as f32 * 15.1;
                let y0 = -18.3 + r as f32 * 11.9;
                let x1 = x0 + 15.1;
                let y1 = y0 + 11.9;
                collector.push_poly_f32(&[(x0, y0), (x1, y0), (x1, y1)]);
                collector.push_poly_f32(&[(x0, y0), (x1, y1), (x0, y1)]);
            }
        }

        let col = Color::from_rgba8(0x3b, 0x52, 0x8b, 255);
        for seam in [None, Some(0.7291667_f32)] {
            let mut pm_seq = Pixmap::new(w, h).unwrap();
            let mut pm_par = Pixmap::new(w, h).unwrap();
            pm_seq.fill(resvg::tiny_skia::Color::WHITE);
            pm_par.fill(resvg::tiny_skia::Color::WHITE);
            collector.rasterize_sequential_reference(&mut pm_seq, &mask, col, 1.0, seam);
            collector.rasterize(&mut pm_par, &mask, col, 1.0, seam);
            assert_pixmaps_bit_identical(&pm_seq, &pm_par, w, &format!("oob_circle seam={seam:?}"));
        }
    }

    #[test]
    fn full_100x100_11band_contourf_matches_sequential_bit_identically() {
        let (w, h) = (675u32, 495u32);
        let mut mask = Mask::new(w, h).unwrap();
        let clip_rect = SkiaRect::from_xywh(62.4, 38.7, 566.3, 412.6).unwrap();
        mask.fill_path(
            &PathBuilder::from_rect(clip_rect),
            FillRule::Winding,
            true,
            Transform::identity(),
        );

        let n = 100usize;
        let g: Vec<f64> = (0..n)
            .map(|i| -3.0 + 6.0 * i as f64 / (n - 1) as f64)
            .collect();
        let mut z = Vec::with_capacity(n * n);
        for &yv in &g {
            for &xv in &g {
                let r2 = xv * xv + yv * yv;
                z.push(r2.sqrt().cos() * (-0.15 * r2).exp());
            }
        }
        let zmin = z.iter().copied().fold(f64::INFINITY, f64::min);
        let zmax = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let levels: Vec<f64> = (0..12)
            .map(|i| zmin + (zmax - zmin) * i as f64 / 11.0)
            .collect();
        let xs: Vec<f64> = g
            .iter()
            .map(|&xv| (62.4 + (xv + 3.0) / 6.0 * 566.3) as f32 as f64)
            .collect();
        let ys: Vec<f64> = g
            .iter()
            .map(|&yv| (38.7 + (1.0 - (yv + 3.0) / 6.0) * 412.6) as f32 as f64)
            .collect();

        let seam = Some((0.35_f32 * (150.0 / 72.0)).max(0.35));
        let mut batch = ContourBandBatch::new();
        let mut pm_seq = Pixmap::new(w, h).unwrap();
        let mut pm_par = Pixmap::new(w, h).unwrap();
        pm_seq.fill(resvg::tiny_skia::Color::WHITE);
        pm_par.fill(resvg::tiny_skia::Color::WHITE);

        let mut poly_buf = [(0.0_f64, 0.0_f64); 8];
        for b in 0..levels.len() - 1 {
            let blo = levels[b];
            let bhi = levels[b + 1];
            let t = b as f32 / (levels.len() - 2) as f32;
            let col = Color::from_rgba8(
                (68.0 + t * 185.0) as u8,
                (1.0 + t * 230.0) as u8,
                (84.0 + (1.0 - t) * 100.0) as u8,
                255,
            );
            let mut single = ContourBandCollector::new();
            batch.begin_band();
            for r in 0..(n - 1) {
                for c in 0..(n - 1) {
                    let p0 = ([xs[c], ys[r]], z[r * n + c]);
                    let p1 = ([xs[c + 1], ys[r]], z[r * n + c + 1]);
                    let p2 = ([xs[c + 1], ys[r + 1]], z[(r + 1) * n + c + 1]);
                    let p3 = ([xs[c], ys[r + 1]], z[(r + 1) * n + c]);
                    for tri in [[p0, p1, p2], [p0, p2, p3]] {
                        let n_p = plotato_core::render_math::clip_tri_to_band_stack(
                            &tri,
                            blo,
                            bhi,
                            &mut poly_buf,
                        );
                        if n_p >= 3 {
                            let pts: Vec<(f32, f32)> = poly_buf[..n_p]
                                .iter()
                                .map(|&(px, py)| (px as f32, py as f32))
                                .collect();
                            single.push_poly_f32(&pts);
                            batch.push_poly_f32(&pts);
                        }
                    }
                }
            }
            single.rasterize_sequential_reference(&mut pm_seq, &mask, col, 1.0, seam);
            batch.end_band(col, 1.0, seam);
        }
        batch.flush(&mut pm_par, &mask);
        assert_pixmaps_bit_identical(&pm_seq, &pm_par, w, "full_100x100_11band");
    }
}
