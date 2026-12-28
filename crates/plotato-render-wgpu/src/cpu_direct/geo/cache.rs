//! Bounded LRU cache for projected `cpu_direct` geographic paths and exact RLE AA coverage.
//!
//! Caches static Natural Earth base layers (boundary, land, lakes, rivers, borders,
//! innerborders, coastlines, graticules) keyed by exact projection + pixel affine transform.
//! For filled layers and thick strokes (`width > 1.0 px`), stores compact run-length-encoded
//! 8-bit anti-aliased coverage spans that composite using the exact `tiny-skia` `lowp`
//! integer pipeline (`div255`), guaranteeing bit-identical RGBA output at a fraction of the cost.

use std::sync::{Arc, Mutex, OnceLock};

use plotato_core::GeoProjection;
use resvg::tiny_skia::{
    Color as SkiaColor, FillRule, Mask, Paint, Path, Pixmap, Stroke, Transform,
};

use crate::cpu_direct::primitives::{DirectMapper, solid_paint};

use super::GeoDirectOptions;

const MAX_CPU_GEO_CACHE: usize = 16;
const MAX_RLE_DIM: u32 = 8192;
const MAX_RLE_PIXELS: usize = 8_000_000;
const SOLID_SPAN_OFFSET: u32 = u32::MAX;

#[inline(always)]
fn div255(v: u16) -> u16 {
    (v + 255) >> 8
}

#[inline]
pub(super) fn can_cache_rle(width: u32, height: u32) -> bool {
    width > 0
        && height > 0
        && width <= MAX_RLE_DIM
        && height <= MAX_RLE_DIM
        && (width as usize).saturating_mul(height as usize) <= MAX_RLE_PIXELS
}

/// Compact run-length-encoded per-pixel AA coverage (0..=255) for a single geometry layer.
pub(super) struct RleCoverage {
    width: u32,
    height: u32,
    // (y, x0, len, data_offset); SOLID_SPAN_OFFSET denotes solid aa == 255.
    spans: Vec<(u16, u16, u16, u32)>,
    alpha_data: Vec<u8>,
}

impl RleCoverage {
    pub(super) fn from_mask(mask: &Mask) -> Option<Self> {
        let w = mask.width();
        let h = mask.height();
        if !can_cache_rle(w, h) {
            return None;
        }
        let wu = w as usize;
        let hu = h as usize;
        let data = mask.data();
        let mut spans = Vec::new();
        let mut alpha_data = Vec::new();
        for y in 0..hu {
            let row = &data[y * wu..(y + 1) * wu];
            let mut x = 0usize;
            while x < wu {
                let v = row[x];
                if v == 0 {
                    x += 1;
                    continue;
                }
                if v == 255 {
                    let x0 = x;
                    x += 1;
                    while x < wu && row[x] == 255 {
                        x += 1;
                    }
                    spans.push((y as u16, x0 as u16, (x - x0) as u16, SOLID_SPAN_OFFSET));
                } else {
                    let x0 = x;
                    let off = alpha_data.len() as u32;
                    while x < wu && row[x] != 0 && row[x] != 255 {
                        alpha_data.push(row[x]);
                        x += 1;
                    }
                    spans.push((y as u16, x0 as u16, (x - x0) as u16, off));
                }
            }
        }
        Some(Self {
            width: w,
            height: h,
            spans,
            alpha_data,
        })
    }

    pub(super) fn from_path(path: &Path, width: u32, height: u32) -> Option<Self> {
        if !can_cache_rle(width, height) {
            return None;
        }
        let mut mask = Mask::new(width, height)?;
        mask.fill_path(path, FillRule::Winding, true, Transform::identity());
        Self::from_mask(&mask)
    }

    pub(super) fn write_to_mask(&self, mask: &mut Mask) {
        if mask.width() != self.width || mask.height() != self.height {
            return;
        }
        let w = self.width as usize;
        let dst = mask.data_mut();
        dst.fill(0);
        for &(y, x0, len, off) in &self.spans {
            let start = y as usize * w + x0 as usize;
            let slice = &mut dst[start..start + len as usize];
            if off == SOLID_SPAN_OFFSET {
                slice.fill(255);
            } else {
                let o = off as usize;
                slice.copy_from_slice(&self.alpha_data[o..o + len as usize]);
            }
        }
    }

    /// Composite a solid color over `pixmap` with `clip_mask`, matching `tiny-skia`'s `lowp`
    /// `UniformColor -> MaskU8 -> (Scale1Float) -> LoadDestination -> SourceOver -> Store`
    /// pipeline bit-for-bit.
    pub(super) fn composite_over_masked(
        &self,
        pixmap: &mut Pixmap,
        clip_mask: &Mask,
        color: SkiaColor,
    ) {
        if pixmap.width() != self.width
            || pixmap.height() != self.height
            || clip_mask.width() != self.width
            || clip_mask.height() != self.height
        {
            return;
        }
        let pm = color.premultiply();
        let sr = (pm.red() * 255.0 + 0.5) as u16;
        let sg = (pm.green() * 255.0 + 0.5) as u16;
        let sb = (pm.blue() * 255.0 + 0.5) as u16;
        let sa = (pm.alpha() * 255.0 + 0.5) as u16;
        if sa == 0 {
            return;
        }
        let w = self.width as usize;
        let dst = pixmap.data_mut();
        let cm_data = clip_mask.data();
        let opaque_px = [sr as u8, sg as u8, sb as u8, sa as u8];

        for &(y, x0, len, off) in &self.spans {
            let row_px = y as usize * w + x0 as usize;
            let len_us = len as usize;
            let cm_slice = &cm_data[row_px..row_px + len_us];
            let dst_slice = &mut dst[row_px * 4..(row_px + len_us) * 4];
            if off == SOLID_SPAN_OFFSET {
                for (px, &cm_u8) in dst_slice.as_chunks_mut::<4>().0.iter_mut().zip(cm_slice) {
                    if cm_u8 == 0 {
                        continue;
                    }
                    if cm_u8 == 255 && sa == 255 {
                        *px = opaque_px;
                        continue;
                    }
                    let (r, g, b, a) = if cm_u8 == 255 {
                        (sr, sg, sb, sa)
                    } else {
                        let cm = cm_u8 as u16;
                        (
                            div255(sr * cm),
                            div255(sg * cm),
                            div255(sb * cm),
                            div255(sa * cm),
                        )
                    };
                    let inv_a = 255 - a;
                    px[0] = (r + div255(px[0] as u16 * inv_a)) as u8;
                    px[1] = (g + div255(px[1] as u16 * inv_a)) as u8;
                    px[2] = (b + div255(px[2] as u16 * inv_a)) as u8;
                    px[3] = (a + div255(px[3] as u16 * inv_a)) as u8;
                }
            } else {
                let aa_slice = &self.alpha_data[off as usize..off as usize + len_us];
                for ((px, &cm_u8), &aa_u8) in dst_slice
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(cm_slice)
                    .zip(aa_slice)
                {
                    if cm_u8 == 0 {
                        continue;
                    }
                    let (mut r, mut g, mut b, mut a) = if cm_u8 == 255 {
                        (sr, sg, sb, sa)
                    } else {
                        let cm = cm_u8 as u16;
                        (
                            div255(sr * cm),
                            div255(sg * cm),
                            div255(sb * cm),
                            div255(sa * cm),
                        )
                    };
                    let aa = aa_u8 as u16;
                    r = div255(r * aa);
                    g = div255(g * aa);
                    b = div255(b * aa);
                    a = div255(a * aa);
                    let inv_a = 255 - a;
                    px[0] = (r + div255(px[0] as u16 * inv_a)) as u8;
                    px[1] = (g + div255(px[1] as u16 * inv_a)) as u8;
                    px[2] = (b + div255(px[2] as u16 * inv_a)) as u8;
                    px[3] = (a + div255(px[3] as u16 * inv_a)) as u8;
                }
            }
        }
    }

    /// Composite a solid color over `pixmap` without a clip mask, matching `tiny-skia`'s
    /// unclipped `Source` (when `color.alpha() == 1.0`) / `SourceOver` `lowp` pipeline.
    pub(super) fn composite_over_unclipped(&self, pixmap: &mut Pixmap, color: SkiaColor) {
        if pixmap.width() != self.width || pixmap.height() != self.height {
            return;
        }
        let is_opaque = color.alpha() == 1.0;
        let pm = color.premultiply();
        let sr = (pm.red() * 255.0 + 0.5) as u16;
        let sg = (pm.green() * 255.0 + 0.5) as u16;
        let sb = (pm.blue() * 255.0 + 0.5) as u16;
        let sa = (pm.alpha() * 255.0 + 0.5) as u16;
        if sa == 0 {
            return;
        }
        let w = self.width as usize;
        let dst = pixmap.data_mut();
        let opaque_px = [sr as u8, sg as u8, sb as u8, sa as u8];

        for &(y, x0, len, off) in &self.spans {
            let row_px = y as usize * w + x0 as usize;
            let len_us = len as usize;
            let dst_slice = &mut dst[row_px * 4..(row_px + len_us) * 4];
            if off == SOLID_SPAN_OFFSET {
                if is_opaque {
                    for px in dst_slice.as_chunks_mut::<4>().0 {
                        *px = opaque_px;
                    }
                } else {
                    let inv_a = 255 - sa;
                    for px in dst_slice.as_chunks_mut::<4>().0 {
                        px[0] = (sr + div255(px[0] as u16 * inv_a)) as u8;
                        px[1] = (sg + div255(px[1] as u16 * inv_a)) as u8;
                        px[2] = (sb + div255(px[2] as u16 * inv_a)) as u8;
                        px[3] = (sa + div255(px[3] as u16 * inv_a)) as u8;
                    }
                }
            } else {
                let aa_slice = &self.alpha_data[off as usize..off as usize + len_us];
                if is_opaque {
                    for (px, &aa_u8) in dst_slice.as_chunks_mut::<4>().0.iter_mut().zip(aa_slice) {
                        let aa = aa_u8 as u16;
                        let inv_aa = 255 - aa;
                        px[0] = div255(px[0] as u16 * inv_aa + sr * aa) as u8;
                        px[1] = div255(px[1] as u16 * inv_aa + sg * aa) as u8;
                        px[2] = div255(px[2] as u16 * inv_aa + sb * aa) as u8;
                        px[3] = div255(px[3] as u16 * inv_aa + sa * aa) as u8;
                    }
                } else {
                    for (px, &aa_u8) in dst_slice.as_chunks_mut::<4>().0.iter_mut().zip(aa_slice) {
                        let aa = aa_u8 as u16;
                        let r = div255(sr * aa);
                        let g = div255(sg * aa);
                        let b = div255(sb * aa);
                        let a = div255(sa * aa);
                        let inv_a = 255 - a;
                        px[0] = (r + div255(px[0] as u16 * inv_a)) as u8;
                        px[1] = (g + div255(px[1] as u16 * inv_a)) as u8;
                        px[2] = (b + div255(px[2] as u16 * inv_a)) as u8;
                        px[3] = (a + div255(px[3] as u16 * inv_a)) as u8;
                    }
                }
            }
        }
    }
}

/// Cached filled polygon layer (`land` or `lakes`).
#[derive(Clone)]
pub(super) enum CachedFillLayer {
    Empty,
    Rle(Arc<RleCoverage>),
    Path(Arc<Path>),
}

impl CachedFillLayer {
    pub(super) fn from_path_opt(path_opt: Option<Path>, width: u32, height: u32) -> Self {
        let Some(path) = path_opt else {
            return Self::Empty;
        };
        if let Some(rle) = RleCoverage::from_path(&path, width, height) {
            Self::Rle(Arc::new(rle))
        } else {
            Self::Path(Arc::new(path))
        }
    }

    pub(super) fn draw_masked(
        &self,
        pixmap: &mut Pixmap,
        clip_mask: &Mask,
        color: plotato_style::Color,
    ) {
        let sk_col = crate::cpu_direct::primitives::to_skia_color(color, 1.0);
        match self {
            Self::Empty => {}
            Self::Rle(rle) => rle.composite_over_masked(pixmap, clip_mask, sk_col),
            Self::Path(path) => {
                let paint = solid_paint(color, 1.0, true);
                pixmap.fill_path(
                    path,
                    &paint,
                    FillRule::Winding,
                    Transform::identity(),
                    Some(clip_mask),
                );
            }
        }
    }
}

/// Cached stroked polyline layer (`rivers`, `borders`, `innerborders`, `coastlines`, graticules).
#[derive(Clone)]
pub(super) enum CachedStrokeLayer {
    Empty,
    Rle(Arc<RleCoverage>),
    HairlinePath(Arc<Path>),
}

impl CachedStrokeLayer {
    pub(super) fn from_path_opt(
        path_opt: Option<Path>,
        stroke: &Stroke,
        width: u32,
        height: u32,
    ) -> Self {
        let Some(path) = path_opt else {
            return Self::Empty;
        };
        let effective = if let Some(ref dash) = stroke.dash {
            let Some(dashed) = path.dash(dash, 1.0) else {
                return Self::Empty;
            };
            dashed
        } else {
            path
        };
        if stroke.width > 1.0 && can_cache_rle(width, height) {
            let Some(stroked) = effective.stroke(stroke, 1.0) else {
                return Self::Empty;
            };
            if let Some(rle) = RleCoverage::from_path(&stroked, width, height) {
                return Self::Rle(Arc::new(rle));
            }
        }
        Self::HairlinePath(Arc::new(effective))
    }

    pub(super) fn draw(
        &self,
        pixmap: &mut Pixmap,
        clip_mask: Option<&Mask>,
        color: plotato_style::Color,
        stroke_no_dash: &Stroke,
    ) {
        let sk_col = crate::cpu_direct::primitives::to_skia_color(color, 1.0);
        match self {
            Self::Empty => {}
            Self::Rle(rle) => {
                if let Some(cm) = clip_mask {
                    rle.composite_over_masked(pixmap, cm, sk_col);
                } else {
                    rle.composite_over_unclipped(pixmap, sk_col);
                }
            }
            Self::HairlinePath(path) => {
                let paint: Paint<'static> = solid_paint(color, 1.0, true);
                pixmap.stroke_path(
                    path,
                    &paint,
                    stroke_no_dash,
                    Transform::identity(),
                    clip_mask,
                );
            }
        }
    }
}

#[derive(Clone, PartialEq)]
pub(super) struct GeoCpuKey {
    projection: GeoProjection,
    center_lon: u64,
    lonlim: Option<(u64, u64)>,
    latlim: Option<(u64, u64)>,
    boundinglat: Option<u64>,
    round_boundary: bool,
    linear_x: Option<(u64, u64, u64)>,
    linear_y: Option<(u64, u64, u64)>,
    max_jump_px: u32,
    pixmap_wh: (u32, u32),
}

impl GeoCpuKey {
    pub(super) fn from_inputs(
        opts: &GeoDirectOptions<'_>,
        mapper: &DirectMapper<'_>,
        max_jump_px: f32,
        pixmap_wh: (u32, u32),
    ) -> Self {
        Self {
            projection: opts.projection,
            center_lon: opts.center_lon.to_bits(),
            lonlim: opts.lonlim.map(|(a, b)| (a.to_bits(), b.to_bits())),
            latlim: opts.latlim.map(|(a, b)| (a.to_bits(), b.to_bits())),
            boundinglat: opts.boundinglat.map(f64::to_bits),
            round_boundary: opts.round_boundary,
            linear_x: mapper
                .linear_x
                .map(|(a, b, c)| (a.to_bits(), b.to_bits(), c.to_bits())),
            linear_y: mapper
                .linear_y
                .map(|(a, b, c)| (a.to_bits(), b.to_bits(), c.to_bits())),
            max_jump_px: max_jump_px.to_bits(),
            pixmap_wh,
        }
    }
}

#[derive(Clone, PartialEq)]
pub(super) struct CpuGratKey {
    pub(super) lon_step: u64,
    pub(super) lat_step: u64,
    pub(super) lon_lines: Option<Vec<u64>>,
    pub(super) lat_lines: Option<Vec<u64>>,
    pub(super) scale_bits: u32,
}

#[derive(Clone, Default)]
pub(super) struct GeoCpuLayers {
    pub(super) boundary_path: Option<Arc<Option<Path>>>,
    pub(super) boundary_rle: Option<Arc<RleCoverage>>,
    pub(super) boundary_stroke: Option<(u32, CachedStrokeLayer)>,
    pub(super) land: Option<CachedFillLayer>,
    pub(super) ortho_coast_arcs: Option<Arc<Vec<Vec<[f64; 2]>>>>,
    pub(super) lakes: Option<CachedFillLayer>,
    pub(super) rivers: Option<(u32, CachedStrokeLayer)>,
    pub(super) borders: Option<(u32, CachedStrokeLayer)>,
    pub(super) innerborders: Option<(u32, CachedStrokeLayer)>,
    pub(super) coastlines: Option<(bool, u32, CachedStrokeLayer)>,
    pub(super) minor_grat: Option<(CpuGratKey, CachedStrokeLayer)>,
    pub(super) major_grat: Option<(CpuGratKey, CachedStrokeLayer)>,
}

struct GeoCpuCacheEntry {
    key: GeoCpuKey,
    layers: GeoCpuLayers,
}

fn cpu_geo_cache() -> &'static Mutex<Vec<GeoCpuCacheEntry>> {
    static CACHE: OnceLock<Mutex<Vec<GeoCpuCacheEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

fn lock_cpu_geo_cache() -> std::sync::MutexGuard<'static, Vec<GeoCpuCacheEntry>> {
    match cpu_geo_cache().lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

pub(super) fn lookup_cpu_geo_layers(key: &GeoCpuKey) -> GeoCpuLayers {
    let mut entries = lock_cpu_geo_cache();
    if let Some(pos) = entries.iter().position(|e| e.key == *key) {
        if pos > 0 {
            let entry = entries.remove(pos);
            entries.insert(0, entry);
        }
        return entries[0].layers.clone();
    }
    GeoCpuLayers::default()
}

pub(super) fn store_cpu_geo_layers(key: GeoCpuKey, updated: &GeoCpuLayers) {
    let mut entries = lock_cpu_geo_cache();
    if let Some(pos) = entries.iter().position(|e| e.key == key) {
        if pos > 0 {
            let entry = entries.remove(pos);
            entries.insert(0, entry);
        }
        merge_cpu_layers(&mut entries[0].layers, updated);
    } else {
        entries.insert(
            0,
            GeoCpuCacheEntry {
                key,
                layers: updated.clone(),
            },
        );
        if entries.len() > MAX_CPU_GEO_CACHE {
            entries.truncate(MAX_CPU_GEO_CACHE);
        }
    }
}

fn merge_cpu_layers(dst: &mut GeoCpuLayers, src: &GeoCpuLayers) {
    if dst.boundary_path.is_none() {
        dst.boundary_path = src.boundary_path.clone();
    }
    if dst.boundary_rle.is_none() {
        dst.boundary_rle = src.boundary_rle.clone();
    }
    if let Some(ref v) = src.boundary_stroke {
        dst.boundary_stroke = Some(v.clone());
    }
    if dst.land.is_none() {
        dst.land = src.land.clone();
    }
    if dst.ortho_coast_arcs.is_none() {
        dst.ortho_coast_arcs = src.ortho_coast_arcs.clone();
    }
    if dst.lakes.is_none() {
        dst.lakes = src.lakes.clone();
    }
    if let Some(ref v) = src.rivers {
        dst.rivers = Some(v.clone());
    }
    if let Some(ref v) = src.borders {
        dst.borders = Some(v.clone());
    }
    if let Some(ref v) = src.innerborders {
        dst.innerborders = Some(v.clone());
    }
    if let Some(ref v) = src.coastlines {
        dst.coastlines = Some(v.clone());
    }
    if let Some(ref v) = src.minor_grat {
        dst.minor_grat = Some(v.clone());
    }
    if let Some(ref v) = src.major_grat {
        dst.major_grat = Some(v.clone());
    }
}

#[cfg(test)]
fn clear_cpu_geo_cache_for_test() {
    lock_cpu_geo_cache().clear();
}

#[cfg(test)]
fn cpu_geo_cache_len_for_test() -> usize {
    lock_cpu_geo_cache().len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render_rgba_cpu_with_layout;
    use plotato_core::{AxesProjection, FigureSpec};
    use plotato_layout::solve_layout;
    use plotato_style::Color;
    use resvg::tiny_skia::{LineCap, LineJoin, PathBuilder, StrokeDash};

    fn make_gradient_bg(w: u32, h: u32) -> Option<Pixmap> {
        let mut pm = Pixmap::new(w, h)?;
        let d = pm.data_mut();
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                d[idx] = ((x * 255) / w) as u8;
                d[idx + 1] = ((y * 255) / h) as u8;
                d[idx + 2] = 117;
                d[idx + 3] = 255;
            }
        }
        Some(pm)
    }

    #[test]
    fn rle_coverage_matches_tiny_skia_masked_and_unclipped() {
        let (w, h) = (180u32, 120u32);
        let Some(bg) = make_gradient_bg(w, h) else {
            panic!("failed to allocate test pixmap");
        };
        let mut cpb = PathBuilder::new();
        cpb.move_to(15.3, 60.0);
        cpb.cubic_to(15.3, 12.7, 164.7, 12.7, 164.7, 60.0);
        cpb.cubic_to(164.7, 107.3, 15.3, 107.3, 15.3, 60.0);
        cpb.close();
        let Some(clip_path) = cpb.finish() else {
            panic!("failed to build clip path");
        };
        let Some(mut clip_mask) = Mask::new(w, h) else {
            panic!("failed to allocate clip mask");
        };
        clip_mask.fill_path(&clip_path, FillRule::Winding, true, Transform::identity());

        // Concave polygon crossing the anti-aliased clip boundary.
        let mut ppb = PathBuilder::new();
        ppb.move_to(5.2, 20.4);
        ppb.line_to(170.8, 35.1);
        ppb.line_to(95.0, 62.7);
        ppb.line_to(162.3, 105.5);
        ppb.line_to(25.6, 98.2);
        ppb.line_to(65.1, 55.0);
        ppb.close();
        let Some(poly_path) = ppb.finish() else {
            panic!("failed to build poly path");
        };

        let colors = [
            Color::from_rgba8(0x2B, 0x5B, 0x84, 255),
            Color::from_rgba8(0xC8, 0x5A, 0x32, 180),
            Color::from_rgba8(0x10, 0x20, 0x30, 64),
        ];

        let Some(fill_rle) = RleCoverage::from_path(&poly_path, w, h) else {
            panic!("failed to build RLE coverage");
        };
        for col in colors {
            let sk_col = crate::cpu_direct::primitives::to_skia_color(col, 1.0);
            let paint = solid_paint(col, 1.0, true);

            let mut ref_masked = bg.clone();
            ref_masked.fill_path(
                &poly_path,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                Some(&clip_mask),
            );
            let mut got_masked = bg.clone();
            fill_rle.composite_over_masked(&mut got_masked, &clip_mask, sk_col);
            assert_eq!(ref_masked.data(), got_masked.data(), "masked fill {col:?}");

            let mut ref_unclipped = bg.clone();
            ref_unclipped.fill_path(
                &poly_path,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
            let mut got_unclipped = bg.clone();
            fill_rle.composite_over_unclipped(&mut got_unclipped, sk_col);
            assert_eq!(
                ref_unclipped.data(),
                got_unclipped.data(),
                "unclipped fill {col:?}"
            );
        }

        // Thick stroke (solid + dashed) with width > 1.0
        for dash in [None, StrokeDash::new(vec![6.0, 3.0], 0.0)] {
            let stroke = Stroke {
                width: 1.75,
                line_cap: LineCap::Round,
                line_join: LineJoin::Round,
                dash,
                ..Stroke::default()
            };
            let stroke_no_dash = Stroke {
                dash: None,
                ..stroke.clone()
            };
            let cached = CachedStrokeLayer::from_path_opt(Some(poly_path.clone()), &stroke, w, h);
            assert!(matches!(cached, CachedStrokeLayer::Rle(_)));
            for col in colors {
                let paint = solid_paint(col, 1.0, true);
                let mut ref_pm = bg.clone();
                ref_pm.stroke_path(
                    &poly_path,
                    &paint,
                    &stroke,
                    Transform::identity(),
                    Some(&clip_mask),
                );
                let mut got_pm = bg.clone();
                cached.draw(&mut got_pm, Some(&clip_mask), col, &stroke_no_dash);
                assert_eq!(ref_pm.data(), got_pm.data(), "masked stroke {col:?}");
            }
        }
    }

    fn build_geo_spec(proj: GeoProjection, center_lon: f64) -> FigureSpec {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = AxesProjection::Geo {
            projection: proj,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Some(Color::from_rgba8(0xD8, 0xEA, 0xF6, 255)),
            land_color: Some(Color::from_rgba8(0xED, 0xEA, 0xE2, 255)),
            show_borders: true,
            show_rivers: true,
            center_lon,
            lonlim: None,
            latlim: None,
            boundinglat: None,
            lon_step: Some(60.0),
            lat_step: Some(30.0),
            show_labels: false,
            show_lon_labels: None,
            show_lat_labels: None,
            dms: false,
            lon_label_sides: None,
            lat_label_sides: None,
            rotate_labels: false,
            lon_lines: None,
            lat_lines: None,
            show_lakes: true,
            round_boundary: false,
            show_minor_graticules: Some(true),
            coast_color: None,
            border_color: None,
            river_color: None,
            lake_color: None,
            show_innerborders: true,
            innerborders_color: None,
        };
        fig
    }

    #[test]
    fn cpu_geo_cache_hit_eviction_and_zero_pixel_diff() {
        let projs = [
            GeoProjection::Robinson,
            GeoProjection::PlateCarree,
            GeoProjection::Orthographic {
                center_lon: -20.0,
                center_lat: 35.0,
            },
        ];
        for proj in projs {
            let spec = build_geo_spec(proj, 0.0);
            let Some(layout) = solve_layout(&spec).ok() else {
                panic!("layout failed for {proj:?}");
            };
            for dpi in [100.0, 150.0] {
                clear_cpu_geo_cache_for_test();
                let Ok(cold) = render_rgba_cpu_with_layout(&spec, &layout, dpi) else {
                    panic!("cold render failed for {proj:?} @ {dpi}");
                };
                let Ok(warm) = render_rgba_cpu_with_layout(&spec, &layout, dpi) else {
                    panic!("warm render failed for {proj:?} @ {dpi}");
                };
                assert_eq!(cold.width, warm.width);
                assert_eq!(cold.height, warm.height);
                assert_eq!(
                    cold.pixels, warm.pixels,
                    "cached vs uncached pixel diff for {proj:?} @ {dpi} DPI"
                );
            }
        }

        // Verify LRU eviction with unique sentinel keys.
        let make_key = |tag: u64| GeoCpuKey {
            projection: GeoProjection::Robinson,
            center_lon: (tag as f64).to_bits(),
            lonlim: None,
            latlim: None,
            boundinglat: None,
            round_boundary: false,
            linear_x: Some((
                98765.0_f64.to_bits(),
                1.0_f64.to_bits(),
                (tag as f64).to_bits(),
            )),
            linear_y: Some((0.0_f64.to_bits(), (-1.0_f64).to_bits(), 100.0_f64.to_bits())),
            max_jump_px: 500.0_f32.to_bits(),
            pixmap_wh: (320, 200),
        };
        for i in 0..(MAX_CPU_GEO_CACHE as u64 + 6) {
            let layers = GeoCpuLayers {
                land: Some(CachedFillLayer::Empty),
                ..Default::default()
            };
            store_cpu_geo_layers(make_key(i), &layers);
        }
        assert!(cpu_geo_cache_len_for_test() <= MAX_CPU_GEO_CACHE);
        assert!(lookup_cpu_geo_layers(&make_key(0)).land.is_none());
        let newest = (MAX_CPU_GEO_CACHE as u64) + 5;
        assert!(lookup_cpu_geo_layers(&make_key(newest)).land.is_some());
    }
}
