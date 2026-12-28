//! Parallel horizontal-strip `tiny-skia` rasterizer for dense filled contour bands.
//!
//! Accumulates band polygons into flat reusable vertex/range buffers, then:
//! - For small bands (`< PARALLEL_POLY_THRESHOLD` polygons, or on `wasm32`), builds one
//!   `Path` and runs `fill_path` (+ optional seam-hiding `stroke_path`) sequentially.
//! - For dense bands (`>= PARALLEL_POLY_THRESHOLD`, e.g. 100×100 `contourf` or global
//!   `geo_robinson` contours), partitions the target `Pixmap` into disjoint horizontal row
//!   strips and renders each strip in parallel via `rayon`, feeding each strip ONLY the
//!   polygons whose vertical bounds overlap that strip. Because every pixel in strip `s`
//!   receives the exact same overlapping polygons in the exact same painter's order with
//!   exact integer `-(sy0 as f32)` row translation, output is bit-identical to sequential
//!   rendering.

use plotato_style::Color;
use resvg::tiny_skia::{
    FillRule, IntSize, LineJoin, Mask, PathBuilder, Pixmap, PixmapMut, Stroke, Transform,
};

use super::primitives::solid_paint;

#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_POLY_THRESHOLD: usize = 256;
#[cfg(not(target_arch = "wasm32"))]
const MIN_STRIP_ROWS: usize = 32;
#[cfg(not(target_arch = "wasm32"))]
const MAX_STRIPS: usize = 8;

/// Flat reusable accumulator for polygons in one filled contour band.
pub(in crate::cpu_direct) struct ContourBandCollector {
    coords: Vec<(f32, f32)>,
    polys: Vec<(u32, u32, f32, f32)>,
    min_y: f32,
    max_y: f32,
}

impl ContourBandCollector {
    pub(in crate::cpu_direct) fn new() -> Self {
        Self {
            coords: Vec::new(),
            polys: Vec::new(),
            min_y: f32::INFINITY,
            max_y: f32::NEG_INFINITY,
        }
    }

    #[inline]
    pub(in crate::cpu_direct) fn clear(&mut self) {
        self.coords.clear();
        self.polys.clear();
        self.min_y = f32::INFINITY;
        self.max_y = f32::NEG_INFINITY;
    }

    #[inline]
    pub(in crate::cpu_direct) fn is_empty(&self) -> bool {
        self.polys.is_empty()
    }

    #[inline]
    pub(in crate::cpu_direct) fn push_poly_f32(&mut self, pts: &[(f32, f32)]) {
        if pts.len() < 3 {
            return;
        }
        let start = self.coords.len() as u32;
        let mut p_min_y = f32::INFINITY;
        let mut p_max_y = f32::NEG_INFINITY;
        for &(x, y) in pts {
            p_min_y = p_min_y.min(y);
            p_max_y = p_max_y.max(y);
            self.coords.push((x, y));
        }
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
        let mut p_min_y = f32::INFINITY;
        let mut p_max_y = f32::NEG_INFINITY;
        for &[x, y] in pts {
            let fx = x as f32;
            let fy = y as f32;
            p_min_y = p_min_y.min(fy);
            p_max_y = p_max_y.max(fy);
            self.coords.push((fx, fy));
        }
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
        #[cfg(not(target_arch = "wasm32"))]
        if self.polys.len() >= PARALLEL_POLY_THRESHOLD
            && self.rasterize_parallel(pixmap, clip_mask, col, alpha, seam_stroke_width)
        {
            return;
        }
        self.rasterize_sequential(pixmap, clip_mask, col, alpha, seam_stroke_width);
    }

    fn rasterize_sequential(
        &self,
        pixmap: &mut Pixmap,
        clip_mask: &Mask,
        col: Color,
        alpha: f32,
        seam_stroke_width: Option<f32>,
    ) {
        let mut pb = PathBuilder::new();
        for &(start, len, _, _) in &self.polys {
            let s = start as usize;
            let slice = &self.coords[s..s + len as usize];
            pb.move_to(slice[0].0, slice[0].1);
            for &(x, y) in &slice[1..] {
                pb.line_to(x, y);
            }
            pb.close();
        }
        let Some(path) = pb.finish() else {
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

    #[cfg(not(target_arch = "wasm32"))]
    fn rasterize_parallel(
        &self,
        pixmap: &mut Pixmap,
        clip_mask: &Mask,
        col: Color,
        alpha: f32,
        seam_stroke_width: Option<f32>,
    ) -> bool {
        use rayon::prelude::*;

        let img_w = pixmap.width() as usize;
        let img_h = pixmap.height() as usize;
        if img_w == 0 || img_h < 2 * MIN_STRIP_ROWS {
            return false;
        }
        let pad = seam_stroke_width.map_or(2.0_f32, |w| w.ceil() + 2.0);
        let y0 = ((self.min_y - pad).floor() as isize).clamp(0, img_h as isize) as usize;
        let y1 = ((self.max_y + pad).ceil() as isize).clamp(y0 as isize, img_h as isize) as usize;
        let active_h = y1.saturating_sub(y0);
        if active_h < 2 * MIN_STRIP_ROWS {
            return false;
        }
        let n_threads = rayon::current_num_threads().clamp(1, MAX_STRIPS);
        let n_strips = (active_h / MIN_STRIP_ROWS).min(n_threads);
        if n_strips < 2 {
            return false;
        }
        let strip_rows = active_h.div_ceil(n_strips);
        let row_bytes = img_w * 4;
        let mask_data = clip_mask.data();
        let paint = solid_paint(col, alpha, true);
        let seam_stroke = seam_stroke_width.map(|width| Stroke {
            width,
            line_join: LineJoin::Round,
            ..Stroke::default()
        });
        let coords = &self.coords;
        let polys = &self.polys;

        let max_poly_h = polys
            .iter()
            .fold(0.0_f32, |acc, &(_, _, lo, hi)| acc.max(hi - lo));
        let stroke_margin = seam_stroke.as_ref().and_then(|_| {
            let m = (max_poly_h.ceil() as usize).saturating_add(pad.ceil() as usize + 2);
            (m <= 64).then_some(m)
        });

        let build_strip_path = |lo_y: f32, hi_y: f32| -> Option<resvg::tiny_skia::Path> {
            let mut pb = PathBuilder::new();
            let mut any = false;
            for &(start, len, p_min_y, p_max_y) in polys {
                if p_max_y < lo_y || p_min_y > hi_y {
                    continue;
                }
                let s = start as usize;
                let slice = &coords[s..s + len as usize];
                pb.move_to(slice[0].0, slice[0].1);
                for &(x, y) in &slice[1..] {
                    pb.line_to(x, y);
                }
                pb.close();
                any = true;
            }
            if any { pb.finish() } else { None }
        };

        if let (Some(st), Some(margin)) = (&seam_stroke, stroke_margin) {
            // Fused single-pass parallel fill + padded-margin stroke (builds each strip Path once
            // and pads top/bottom by `margin` rows so hairline DDA edges touching `[sy0..sy1]`
            // are never clipped at strip boundaries, matching sequential output bit-for-bit).
            let snap_y0 = y0.saturating_sub(margin);
            let snap_y1 = (y1 + margin).min(img_h);
            let src_snap = pixmap.data()[snap_y0 * row_bytes..snap_y1 * row_bytes].to_vec();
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
                    let Some(path) = build_strip_path(sy0 as f32 - pad, sy1 as f32 + pad) else {
                        return;
                    };
                    let py0 = sy0.saturating_sub(margin);
                    let py1 = (sy1 + margin).min(img_h);
                    let ph = py1 - py0;
                    let Some(size) = IntSize::from_wh(img_w as u32, ph as u32) else {
                        return;
                    };
                    let mask_slice = &mask_data[py0 * img_w..py1 * img_w];
                    let Some(strip_mask) = Mask::from_vec(mask_slice.to_vec(), size) else {
                        return;
                    };
                    let snap_off = (py0 - snap_y0) * row_bytes;
                    let mut scratch = src_snap[snap_off..snap_off + ph * row_bytes].to_vec();
                    let Some(mut strip_pm) =
                        PixmapMut::from_bytes(&mut scratch, img_w as u32, ph as u32)
                    else {
                        return;
                    };
                    let ts = Transform::from_translate(0.0, -(py0 as f32));
                    strip_pm.fill_path(&path, &paint, FillRule::Winding, ts, Some(&strip_mask));
                    strip_pm.stroke_path(&path, &paint, st, ts, Some(&strip_mask));
                    let copy_off = (sy0 - py0) * row_bytes;
                    dst_chunk.copy_from_slice(&scratch[copy_off..copy_off + sh * row_bytes]);
                });
            return true;
        }

        // Fill-only (or oversized-polygon fallback) parallel in-place fill_path.
        {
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
                    let Some(path) = build_strip_path(sy0 as f32 - pad, sy1 as f32 + pad) else {
                        return;
                    };
                    let Some(size) = IntSize::from_wh(img_w as u32, sh as u32) else {
                        return;
                    };
                    let mask_slice = &mask_data[sy0 * img_w..sy1 * img_w];
                    let Some(strip_mask) = Mask::from_vec(mask_slice.to_vec(), size) else {
                        return;
                    };
                    let Some(mut strip_pm) =
                        PixmapMut::from_bytes(dst_chunk, img_w as u32, sh as u32)
                    else {
                        return;
                    };
                    let ts = Transform::from_translate(0.0, -(sy0 as f32));
                    strip_pm.fill_path(&path, &paint, FillRule::Winding, ts, Some(&strip_mask));
                });
        }

        if let Some(st) = &seam_stroke {
            let mut pb = PathBuilder::new();
            for &(start, len, _, _) in polys {
                let s = start as usize;
                let slice = &coords[s..s + len as usize];
                pb.move_to(slice[0].0, slice[0].1);
                for &(x, y) in &slice[1..] {
                    pb.line_to(x, y);
                }
                pb.close();
            }
            if let Some(path) = pb.finish() {
                pixmap.stroke_path(&path, &paint, st, Transform::identity(), Some(clip_mask));
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use resvg::tiny_skia::Rect as SkiaRect;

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
        for seam in [None, Some(0.75_f32)] {
            let mut pm_seq = Pixmap::new(w, h).unwrap();
            let mut pm_par = Pixmap::new(w, h).unwrap();
            pm_seq.fill(resvg::tiny_skia::Color::WHITE);
            pm_par.fill(resvg::tiny_skia::Color::WHITE);
            collector.rasterize_sequential(&mut pm_seq, &mask, col, 1.0, seam);
            collector.rasterize(&mut pm_par, &mask, col, 1.0, seam);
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
                            "seam={seam:?} diff at ({}, {}): seq={a:?} par={b:?}",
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
                "parallel contour rasterization drifted from sequential (seam={seam:?})"
            );
        }
    }
}
