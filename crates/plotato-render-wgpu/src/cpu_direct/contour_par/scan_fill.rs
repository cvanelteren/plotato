//! Bit-identical direct `4x` supersampled straight-line polygon fill rasterizer.
//!
//! Replicates `tiny-skia`'s `scan::path_aa::fill_path` (`LineEdge::new`, `line_clipper::clip`,
//! `walk_edges`, `SuperBlitter`, and `lowp` `MaskU8 -> Scale1Float -> SourceOver`) directly
//! from flat `(coords, polys)` arenas onto a horizontal strip slice `dst_chunk`:
//! - Zero `PathBuilder` / `Path` / `Mask` heap allocations (reuses thread-local scratch buffers).
//! - Builds `LineEdge`s in full-image coordinates and fast-forwards to `sy0 << 2`, eliminating
//!   all strip-boundary edge chopping drift while writing 100% in-place with zero margin padding.
//! - Uses compact 20-byte `LineEdge` structs (vs `tiny-skia`'s 88-byte `enum Edge`), O(E)
//!   bucket binning by `first_y`, and flat L1-resident coverage rows instead of RLE `AlphaRuns`.
//! - Fast-paths full-coverage (`aa == 255`) opaque (`sa == 255`) interior pixels (`mask == 255`)
//!   with direct 4-byte writes while preserving bit-identical `lowp` `SourceOver` on all AA edges.

use std::cell::RefCell;

use plotato_style::Color;

use super::clip::{clip_line_to_image, div255};
use crate::cpu_direct::primitives::to_skia_color;

const SHIFT: i32 = 2;
const SCALE: u32 = 1 << SHIFT;
const MASK: u32 = SCALE - 1;
const MAX_SCRATCH_EDGES: usize = 131_072;
const MAX_SCRATCH_WIDTH: usize = 8192;

#[derive(Clone, Copy)]
struct LineEdge {
    x: i32,
    dx: i32,
    first_y: i32,
    last_y: i32,
    winding: i8,
}

#[derive(Clone, Copy)]
struct ActiveEdge {
    x: i32,
    dx: i32,
    last_y: i32,
    winding: i8,
}

/// Precomputed `tiny-skia` `lowp` premultiplied solid fill color.
#[derive(Clone, Copy)]
pub(super) struct FillColor {
    sr: u16,
    sg: u16,
    sb: u16,
    sa: u16,
    solid_rgba: [u8; 4],
}

impl FillColor {
    #[inline]
    pub(super) fn new(col: Color, alpha: f32) -> Option<Self> {
        let skia_col = to_skia_color(col, alpha);
        if skia_col.alpha() <= 0.0 {
            return None;
        }
        let pm = skia_col.premultiply();
        let sr = (pm.red() * 255.0 + 0.5) as u16;
        let sg = (pm.green() * 255.0 + 0.5) as u16;
        let sb = (pm.blue() * 255.0 + 0.5) as u16;
        let sa = (pm.alpha() * 255.0 + 0.5) as u16;
        Some(Self {
            sr,
            sg,
            sb,
            sa,
            solid_rgba: [sr as u8, sg as u8, sb as u8, sa as u8],
        })
    }
}

struct ScanFillScratch {
    edges: Vec<LineEdge>,
    bucket_counts: Vec<u32>,
    bucket_offsets: Vec<u32>,
    bucket_write: Vec<u32>,
    sorted_edges: Vec<LineEdge>,
    active: Vec<ActiveEdge>,
    cov: Vec<u8>,
}

impl ScanFillScratch {
    const fn new() -> Self {
        Self {
            edges: Vec::new(),
            bucket_counts: Vec::new(),
            bucket_offsets: Vec::new(),
            bucket_write: Vec::new(),
            sorted_edges: Vec::new(),
            active: Vec::new(),
            cov: Vec::new(),
        }
    }

    fn shrink_if_oversized(&mut self) {
        if self.edges.capacity() > MAX_SCRATCH_EDGES {
            self.edges = Vec::new();
        }
        if self.sorted_edges.capacity() > MAX_SCRATCH_EDGES {
            self.sorted_edges = Vec::new();
        }
        if self.active.capacity() > MAX_SCRATCH_EDGES {
            self.active = Vec::new();
        }
        if self.cov.capacity() > MAX_SCRATCH_WIDTH {
            self.cov = Vec::new();
        }
    }
}

thread_local! {
    static SCAN_SCRATCH: RefCell<ScanFillScratch> = const { RefCell::new(ScanFillScratch::new()) };
}

/// Parameters for filling one contour band onto a horizontal strip slice.
pub(super) struct StripFillParams<'a> {
    pub(super) dst: &'a mut [u8],
    pub(super) mask: &'a [u8],
    pub(super) img_w: usize,
    pub(super) img_h: usize,
    pub(super) sy0: usize,
    pub(super) sy1: usize,
    pub(super) color: FillColor,
    pub(super) opaque_x: (usize, usize),
    pub(super) band_contained_in_image: bool,
}

/// Fill all polygons indexed by `poly_indices` using `FillRule::Winding` directly onto the
/// horizontal strip `[sy0..sy1)`, matching `tiny-skia::Pixmap::fill_path` bit-for-bit.
pub(super) fn fill_band_strip(
    coords: &[(f32, f32)],
    polys: &[(u32, u32, f32, f32)],
    poly_indices: &[u32],
    params: StripFillParams<'_>,
) {
    if poly_indices.is_empty() || params.sy0 >= params.sy1 || params.img_w == 0 {
        return;
    }
    SCAN_SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        fill_band_strip_with_scratch(&mut s, coords, polys, poly_indices, params);
        s.shrink_if_oversized();
    });
}

fn fill_band_strip_with_scratch(
    s: &mut ScanFillScratch,
    coords: &[(f32, f32)],
    polys: &[(u32, u32, f32, f32)],
    poly_indices: &[u32],
    params: StripFillParams<'_>,
) {
    let img_w = params.img_w;
    let img_h = params.img_h;
    let sy0 = params.sy0;
    let sy1 = params.sy1;
    let start_sub_y = (sy0 << SHIFT) as i32;
    let stop_sub_y = (sy1 << SHIFT) as i32;
    let n_sub_rows = (stop_sub_y - start_sub_y) as usize;
    let right_clip = (img_w << SHIFT) as u32;

    s.edges.clear();
    let mut clipped_pts = [(0.0_f32, 0.0_f32); 4];
    let img_w_f = img_w as f32;
    let img_h_f = img_h as f32;

    if params.band_contained_in_image {
        for &pi in poly_indices {
            let (ps, plen, _, _) = polys[pi as usize];
            let slice = &coords[ps as usize..ps as usize + plen as usize];
            let first = slice[0];
            let mut prev = first;
            for &cur in &slice[1..] {
                if let Some(edge) = build_line_edge_in_strip(prev, cur, start_sub_y, stop_sub_y) {
                    push_edge_with_vertical_combine(&mut s.edges, edge);
                }
                prev = cur;
            }
            if let Some(edge) = build_line_edge_in_strip(prev, first, start_sub_y, stop_sub_y) {
                push_edge_with_vertical_combine(&mut s.edges, edge);
            }
        }
    } else {
        for &pi in poly_indices {
            let (ps, plen, _, _) = polys[pi as usize];
            let slice = &coords[ps as usize..ps as usize + plen as usize];
            let first = slice[0];
            let mut prev = first;
            for &cur in &slice[1..] {
                let n = clip_line_to_image(prev, cur, img_w_f, img_h_f, &mut clipped_pts);
                for k in 1..n {
                    if let Some(edge) = build_line_edge_in_strip(
                        clipped_pts[k - 1],
                        clipped_pts[k],
                        start_sub_y,
                        stop_sub_y,
                    ) {
                        push_edge_with_vertical_combine(&mut s.edges, edge);
                    }
                }
                prev = cur;
            }
            let n = clip_line_to_image(prev, first, img_w_f, img_h_f, &mut clipped_pts);
            for k in 1..n {
                if let Some(edge) = build_line_edge_in_strip(
                    clipped_pts[k - 1],
                    clipped_pts[k],
                    start_sub_y,
                    stop_sub_y,
                ) {
                    push_edge_with_vertical_combine(&mut s.edges, edge);
                }
            }
        }
    }

    if s.edges.len() < 2 {
        return;
    }

    // Bucket edges into `n_sub_rows` buckets by `clamped_y = (edge.first_y - start_sub_y).max(0)`.
    // Bucket 0 holds both pre-existing edges (`first_y < start_sub_y`) and edges starting at
    // `start_sub_y`; buckets 1..n_sub_rows hold edges starting at `start_sub_y + b`.
    s.bucket_counts.clear();
    s.bucket_counts.resize(n_sub_rows, 0);
    for e in &s.edges {
        let b = (e.first_y - start_sub_y).max(0) as usize;
        s.bucket_counts[b] += 1;
    }
    s.bucket_offsets.clear();
    s.bucket_offsets.resize(n_sub_rows + 1, 0);
    let mut acc = 0u32;
    for b in 0..n_sub_rows {
        s.bucket_offsets[b] = acc;
        acc += s.bucket_counts[b];
    }
    s.bucket_offsets[n_sub_rows] = acc;
    s.bucket_write.clear();
    s.bucket_write
        .extend_from_slice(&s.bucket_offsets[..n_sub_rows]);
    s.sorted_edges.resize(
        acc as usize,
        LineEdge {
            x: 0,
            dx: 0,
            first_y: 0,
            last_y: 0,
            winding: 0,
        },
    );
    for &e in &s.edges {
        let b = (e.first_y - start_sub_y).max(0) as usize;
        let pos = s.bucket_write[b] as usize;
        s.sorted_edges[pos] = e;
        s.bucket_write[b] = (pos + 1) as u32;
    }

    // Fast-forward edges in bucket 0 (`first_y < start_sub_y`) to `start_sub_y` and stable-sort
    // each bucket by `x` (matching `tiny-skia`'s `edges.sort_by((first_y, x))` + `insert_new_edges`).
    let b0_end = s.bucket_offsets[1] as usize;
    for e in &mut s.sorted_edges[..b0_end] {
        if e.first_y < start_sub_y {
            let steps = start_sub_y - e.first_y;
            e.x = e.x.wrapping_add(e.dx.wrapping_mul(steps));
        }
    }
    // For bucket 0, newer edges (`first_y == start_sub_y`) are inserted before older edges at
    // equal `x` in `tiny-skia`'s `insert_new_edges` (`edges[after].x >= edges[new].x`).
    s.sorted_edges[..b0_end].sort_by(|a, b| a.x.cmp(&b.x).then_with(|| b.first_y.cmp(&a.first_y)));
    for b in 1..n_sub_rows {
        let o0 = s.bucket_offsets[b] as usize;
        let o1 = s.bucket_offsets[b + 1] as usize;
        if o1 - o0 > 1 {
            s.sorted_edges[o0..o1].sort_by_key(|e| e.x);
        }
    }

    if s.cov.len() < img_w {
        s.cov.resize(img_w, 0);
    }
    s.active.clear();
    let mut dirty_lo = img_w;
    let mut dirty_hi = 0usize;

    for row_idx in 0..n_sub_rows {
        let curr_y = start_sub_y + row_idx as i32;
        let o0 = s.bucket_offsets[row_idx] as usize;
        let o1 = s.bucket_offsets[row_idx + 1] as usize;
        if o0 < o1 {
            insert_bucket_edges(&mut s.active, &s.sorted_edges[o0..o1]);
        }

        if !s.active.is_empty() {
            let max_value = ((1u32 << (8 - SHIFT)) - (((curr_y as u32 & MASK) + 1) >> SHIFT)) as u8;
            let mut w = 0i32;
            let mut left = 0u32;
            let mut i = 0usize;
            while i < s.active.len() {
                let x = ((s.active[i].x + (1 << 15)) >> 16).max(0) as u32;
                if w == 0 {
                    left = x;
                }
                w += i32::from(s.active[i].winding);
                if w == 0 && x > left {
                    accumulate_span(
                        &mut s.cov,
                        left,
                        x.min(right_clip),
                        max_value,
                        &mut dirty_lo,
                        &mut dirty_hi,
                    );
                }
                i += 1;
            }
            if w != 0 && right_clip > left {
                accumulate_span(
                    &mut s.cov,
                    left,
                    right_clip,
                    max_value,
                    &mut dirty_lo,
                    &mut dirty_hi,
                );
            }

            // Advance active edges to next subpixel scanline and maintain X-sorted order.
            let mut write = 0usize;
            for read in 0..s.active.len() {
                let mut e = s.active[read];
                if e.last_y == curr_y {
                    continue;
                }
                e.x = e.x.wrapping_add(e.dx);
                let mut pos = write;
                while pos > 0 && s.active[pos - 1].x > e.x {
                    s.active[pos] = s.active[pos - 1];
                    pos -= 1;
                }
                s.active[pos] = e;
                write += 1;
            }
            s.active.truncate(write);
        }

        // Flush completed pixel row every 4 subpixel rows (when `curr_y & 3 == 3`).
        if (curr_y as u32 & MASK) == MASK && dirty_lo < dirty_hi {
            let py = (curr_y >> SHIFT) as usize;
            let mut target = RowFlushTarget {
                dst: params.dst,
                mask: params.mask,
                img_w,
                sy0,
                py,
                color: params.color,
                opaque_x: params.opaque_x,
            };
            target.flush_row(&mut s.cov, dirty_lo, dirty_hi);
            dirty_lo = img_w;
            dirty_hi = 0;
        }
    }
}

/// Merge newly starting edges (already sorted by `x`) into `active` (also sorted by `x`),
/// placing new edges BEFORE existing edges with equal `x` (matching `tiny-skia::insert_new_edges`).
#[inline]
fn insert_bucket_edges(active: &mut Vec<ActiveEdge>, new_edges: &[LineEdge]) {
    if active.is_empty() {
        active.extend(new_edges.iter().map(|e| ActiveEdge {
            x: e.x,
            dx: e.dx,
            last_y: e.last_y,
            winding: e.winding,
        }));
        return;
    }
    let old_len = active.len();
    let add_len = new_edges.len();
    active.resize(
        old_len + add_len,
        ActiveEdge {
            x: 0,
            dx: 0,
            last_y: 0,
            winding: 0,
        },
    );
    let mut i = old_len;
    let mut j = add_len;
    let mut dst = old_len + add_len;
    while i > 0 && j > 0 {
        dst -= 1;
        // Equal x: existing edge goes to the right (so new edge sits to the left).
        if active[i - 1].x >= new_edges[j - 1].x {
            i -= 1;
            active[dst] = active[i];
        } else {
            j -= 1;
            let e = new_edges[j];
            active[dst] = ActiveEdge {
                x: e.x,
                dx: e.dx,
                last_y: e.last_y,
                winding: e.winding,
            };
        }
    }
    while j > 0 {
        dst -= 1;
        j -= 1;
        let e = new_edges[j];
        active[dst] = ActiveEdge {
            x: e.x,
            dx: e.dx,
            last_y: e.last_y,
            winding: e.winding,
        };
    }
}

/// Exact replica of `tiny-skia::scan::path_aa::SuperBlitter::blit_h` + `AlphaRuns::add`.
#[inline(always)]
fn accumulate_span(
    cov: &mut [u8],
    start: u32,
    stop: u32,
    max_value: u8,
    dirty_lo: &mut usize,
    dirty_hi: &mut usize,
) {
    if stop <= start {
        return;
    }
    let mut fb = start & MASK;
    let mut fe = stop & MASK;
    let mut n = (stop as i32 >> SHIFT) - (start as i32 >> SHIFT) - 1;
    if n < 0 {
        fb = fe - fb;
        n = 0;
        fe = 0;
    } else if fb == 0 {
        n += 1;
    } else {
        fb = SCALE - fb;
    }

    let mut px = (start >> SHIFT) as usize;
    let w = cov.len();
    if px >= w {
        return;
    }
    if px < *dirty_lo {
        *dirty_lo = px;
    }

    if fb != 0 {
        let a = (fb << (8 - 2 * SHIFT)) as u16;
        let tmp = u16::from(cov[px]) + a;
        cov[px] = (tmp - (tmp >> 8)) as u8;
        px += 1;
    }
    if n > 0 {
        let end = (px + n as usize).min(w);
        let mv = u16::from(max_value);
        for slot in &mut cov[px..end] {
            let tmp = u16::from(*slot) + mv;
            *slot = (tmp - (tmp >> 8)) as u8;
        }
        px = end;
    }
    if fe != 0 && px < w {
        let a = (fe << (8 - 2 * SHIFT)) as u16;
        let tmp = u16::from(cov[px]) + a;
        cov[px] = (tmp - (tmp >> 8)) as u8;
        px += 1;
    }
    if px > *dirty_hi {
        *dirty_hi = px;
    }
}

struct RowFlushTarget<'a> {
    dst: &'a mut [u8],
    mask: &'a [u8],
    img_w: usize,
    sy0: usize,
    py: usize,
    color: FillColor,
    opaque_x: (usize, usize),
}

impl RowFlushTarget<'_> {
    #[inline]
    fn flush_row(&mut self, cov: &mut [u8], lo: usize, hi: usize) {
        let row_dst_base = (self.py - self.sy0) * self.img_w;
        let row_mask_base = self.py * self.img_w;
        let fully_opaque_paint = self.color.sa == 255;
        let (ox0, ox1) = self.opaque_x;

        let mid_lo = ox0.clamp(lo, hi);
        let mid_hi = ox1.clamp(mid_lo, hi);

        self.flush_masked_span(row_dst_base, row_mask_base, cov, lo, mid_lo);

        // Center unmasked interior `[mid_lo..mid_hi)` (every mask byte is 255).
        if mid_lo < mid_hi {
            let dst_row = &mut self.dst[row_dst_base * 4..(row_dst_base + self.img_w) * 4];
            let dst_px = dst_row.as_chunks_mut::<4>().0;
            if fully_opaque_paint {
                let solid = self.color.solid_rgba;
                for (px_out, aa_slot) in dst_px[mid_lo..mid_hi]
                    .iter_mut()
                    .zip(cov[mid_lo..mid_hi].iter_mut())
                {
                    let aa = *aa_slot;
                    if aa == 0 {
                        continue;
                    }
                    *aa_slot = 0;
                    if aa == 255 {
                        *px_out = solid;
                    } else {
                        let c = aa as u16;
                        let r = div255(self.color.sr * c);
                        let g = div255(self.color.sg * c);
                        let b = div255(self.color.sb * c);
                        let a = div255(self.color.sa * c);
                        let inv_a = 255 - a;
                        px_out[0] = (r + div255(px_out[0] as u16 * inv_a)) as u8;
                        px_out[1] = (g + div255(px_out[1] as u16 * inv_a)) as u8;
                        px_out[2] = (b + div255(px_out[2] as u16 * inv_a)) as u8;
                        px_out[3] = (a + div255(px_out[3] as u16 * inv_a)) as u8;
                    }
                }
            } else {
                for (px_out, aa_slot) in dst_px[mid_lo..mid_hi]
                    .iter_mut()
                    .zip(cov[mid_lo..mid_hi].iter_mut())
                {
                    let aa = *aa_slot;
                    if aa == 0 {
                        continue;
                    }
                    *aa_slot = 0;
                    let c = aa as u16;
                    let r = div255(self.color.sr * c);
                    let g = div255(self.color.sg * c);
                    let b = div255(self.color.sb * c);
                    let a = div255(self.color.sa * c);
                    let inv_a = 255 - a;
                    px_out[0] = (r + div255(px_out[0] as u16 * inv_a)) as u8;
                    px_out[1] = (g + div255(px_out[1] as u16 * inv_a)) as u8;
                    px_out[2] = (b + div255(px_out[2] as u16 * inv_a)) as u8;
                    px_out[3] = (a + div255(px_out[3] as u16 * inv_a)) as u8;
                }
            }
        }

        self.flush_masked_span(row_dst_base, row_mask_base, cov, mid_hi, hi);
    }

    #[inline]
    fn flush_masked_span(
        &mut self,
        row_dst_base: usize,
        row_mask_base: usize,
        cov: &mut [u8],
        lo: usize,
        hi: usize,
    ) {
        if lo >= hi {
            return;
        }
        for (rel_x, aa_slot) in cov[lo..hi].iter_mut().enumerate() {
            let aa = *aa_slot;
            if aa == 0 {
                continue;
            }
            *aa_slot = 0;
            let x = lo + rel_x;
            let mask_a = self.mask[row_mask_base + x];
            if mask_a == 0 {
                continue;
            }
            let m = mask_a as u16;
            let c = aa as u16;
            let r = div255(div255(self.color.sr * m) * c);
            let g = div255(div255(self.color.sg * m) * c);
            let b = div255(div255(self.color.sb * m) * c);
            let a = div255(div255(self.color.sa * m) * c);
            let off = (row_dst_base + x) * 4;
            let inv_a = 255 - a;
            self.dst[off] = (r + div255(self.dst[off] as u16 * inv_a)) as u8;
            self.dst[off + 1] = (g + div255(self.dst[off + 1] as u16 * inv_a)) as u8;
            self.dst[off + 2] = (b + div255(self.dst[off + 2] as u16 * inv_a)) as u8;
            self.dst[off + 3] = (a + div255(self.dst[off + 3] as u16 * inv_a)) as u8;
        }
    }
}

/// Exact replica of `tiny-skia::edge::LineEdge::new(p0, p1, 2)`, early-exiting before division
/// when the edge is horizontal or completely outside `[start_sub_y..stop_sub_y)`.
#[inline(always)]
fn build_line_edge_in_strip(
    p0: (f32, f32),
    p1: (f32, f32),
    start_sub_y: i32,
    stop_sub_y: i32,
) -> Option<LineEdge> {
    const SCALE_F32: f32 = (1 << (SHIFT + 6)) as f32;
    let mut x0 = (p0.0 * SCALE_F32) as i32;
    let mut y0 = (p0.1 * SCALE_F32) as i32;
    let mut x1 = (p1.0 * SCALE_F32) as i32;
    let mut y1 = (p1.1 * SCALE_F32) as i32;
    let mut winding = 1i8;
    if y0 > y1 {
        core::mem::swap(&mut x0, &mut x1);
        core::mem::swap(&mut y0, &mut y1);
        winding = -1;
    }
    let top = (y0 + 32) >> 6;
    let bottom = (y1 + 32) >> 6;
    if top == bottom || bottom - 1 < start_sub_y || top >= stop_sub_y {
        return None;
    }
    if x0 == x1 {
        return Some(LineEdge {
            x: x0.wrapping_shl(10),
            dx: 0,
            first_y: top,
            last_y: bottom - 1,
            winding,
        });
    }
    let slope = fdot6_div(x1 - x0, y1 - y0);
    let dy = (top << 6) + 32 - y0;
    let mul = ((i64::from(slope) * i64::from(dy)) >> 16) as i32;
    let x = (x0 + mul).wrapping_shl(10);
    Some(LineEdge {
        x,
        dx: slope,
        first_y: top,
        last_y: bottom - 1,
        winding,
    })
}

#[inline(always)]
fn fdot6_div(a: i32, b: i32) -> i32 {
    if i16::try_from(a).is_ok() {
        a.wrapping_shl(16) / b
    } else {
        let v = ((a as i64).wrapping_shl(16)) / (b as i64);
        v.clamp(i32::MIN as i64, i32::MAX as i64) as i32
    }
}

/// Exact replica of `tiny-skia::edge_builder::BasicEdgeBuilder::push_line` vertical combining.
#[inline(always)]
fn push_edge_with_vertical_combine(edges: &mut Vec<LineEdge>, edge: LineEdge) {
    if edge.dx == 0
        && let Some(last) = edges.last_mut()
        && last.dx == 0
        && edge.x == last.x
    {
        if edge.winding == last.winding {
            if edge.last_y + 1 == last.first_y {
                last.first_y = edge.first_y;
                return;
            }
            if edge.first_y == last.last_y + 1 {
                last.last_y = edge.last_y;
                return;
            }
        } else if edge.first_y == last.first_y {
            if edge.last_y == last.last_y {
                edges.pop();
                return;
            }
            if edge.last_y < last.last_y {
                last.first_y = edge.last_y + 1;
                return;
            }
            last.first_y = last.last_y + 1;
            last.last_y = edge.last_y;
            last.winding = edge.winding;
            return;
        } else if edge.last_y == last.last_y {
            if edge.first_y > last.first_y {
                last.last_y = edge.first_y - 1;
            } else {
                last.last_y = last.first_y - 1;
                last.first_y = edge.first_y;
                last.winding = edge.winding;
            }
            return;
        }
    }
    edges.push(edge);
}
