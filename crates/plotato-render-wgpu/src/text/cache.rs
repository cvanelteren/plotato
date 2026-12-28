//! Lock-free thread-local glyph alpha-mask cache with direct-indexed ASCII fastpath.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use fontdue::Font;
use plotato_style::{FontWeight, MathFontStyle, TextAlign};

use super::TextLabel;
use super::fonts::{
    ASCII_LEN, ASCII_MAX, ASCII_MIN, FontPack, GlyphEntry, GlyphKey, MAX_GLYPH_CACHE_ENTRIES,
    load_fonts_for_family,
};
use super::layout_runs::PlacedLabel;
use super::raster::{InkColor, MaskView, PixelSurface, blit_glyph_unrotated};

const MAX_ASCII_PAGES: usize = 16;

#[derive(Clone, Copy)]
pub(super) enum GlyphRef {
    Ascii { page: u8, idx: u8 },
    General(GlyphKey),
}

pub(super) struct AsciiGlyphPage {
    pub(super) font_slot: u8,
    pub(super) size_key: u32,
    pub(super) px_bits: u32,
    pub(super) entries: Box<[Option<GlyphEntry>; ASCII_LEN]>,
}

impl AsciiGlyphPage {
    fn new(font_slot: u8, size_key: u32, px_bits: u32) -> Self {
        Self {
            font_slot,
            size_key,
            px_bits,
            entries: Box::new(std::array::from_fn(|_| None)),
        }
    }
}

pub(super) struct GlyphStore {
    ascii_pages: Vec<AsciiGlyphPage>,
    general: HashMap<GlyphKey, GlyphEntry>,
    ascii_entry_count: usize,
}

impl GlyphStore {
    fn new() -> Self {
        Self {
            ascii_pages: Vec::with_capacity(8),
            general: HashMap::with_capacity(256),
            ascii_entry_count: 0,
        }
    }

    pub(super) fn clear(&mut self) {
        self.ascii_pages.clear();
        self.general.clear();
        self.ascii_entry_count = 0;
    }

    #[inline]
    pub(super) fn total_entries(&self) -> usize {
        self.ascii_entry_count + self.general.len()
    }

    #[inline]
    pub(super) fn try_get_or_create_ascii_page(
        &mut self,
        font_slot: u8,
        size_key: u32,
        px_bits: u32,
    ) -> Option<usize> {
        for (i, page) in self.ascii_pages.iter().enumerate() {
            if page.font_slot == font_slot && page.size_key == size_key {
                return Some(i);
            }
        }
        if self.ascii_pages.len() >= MAX_ASCII_PAGES {
            return None;
        }
        let idx = self.ascii_pages.len();
        self.ascii_pages
            .push(AsciiGlyphPage::new(font_slot, size_key, px_bits));
        Some(idx)
    }

    #[inline]
    pub(super) fn ensure_ascii_glyph(
        &mut self,
        page_idx: usize,
        ascii_idx: usize,
        font: &Font,
        glyph_id: u16,
        run_px: f32,
    ) -> &GlyphEntry {
        let slot = &mut self.ascii_pages[page_idx].entries[ascii_idx];
        if slot.is_none() {
            *slot = Some(font.rasterize_indexed(glyph_id, run_px));
            self.ascii_entry_count += 1;
        }
        slot.get_or_insert_with(|| font.rasterize_indexed(glyph_id, run_px))
    }

    #[inline]
    pub(super) fn ascii_page(&self, page_idx: usize) -> &AsciiGlyphPage {
        &self.ascii_pages[page_idx]
    }

    #[inline]
    pub(super) fn ensure_general_glyph(
        &mut self,
        key: GlyphKey,
        font: &Font,
        ch: char,
        run_px: f32,
    ) -> (GlyphRef, &GlyphEntry) {
        let entry = self
            .general
            .entry(key)
            .or_insert_with(|| font.rasterize(ch, run_px));
        (GlyphRef::General(key), entry)
    }

    #[inline]
    pub(super) fn lookup_ascii_advance(
        &self,
        font_slot: u8,
        size_key: u32,
        px_bits: u32,
        ascii_idx: usize,
    ) -> Option<f32> {
        for page in &self.ascii_pages {
            if page.font_slot == font_slot && page.size_key == size_key {
                if page.px_bits == px_bits {
                    return page.entries[ascii_idx]
                        .as_ref()
                        .map(|(m, _)| m.advance_width);
                }
                return None;
            }
        }
        None
    }

    #[inline]
    pub(super) fn bitmap(&self, gref: GlyphRef) -> Option<&[u8]> {
        match gref {
            GlyphRef::Ascii { page, idx } => self
                .ascii_pages
                .get(page as usize)?
                .entries
                .get(idx as usize)?
                .as_ref()
                .map(|(_, bmp)| bmp.as_slice()),
            GlyphRef::General(key) => self.general.get(&key).map(|(_, bmp)| bmp.as_slice()),
        }
    }
}

pub(super) struct ThreadTextState {
    initialized: bool,
    font_gen: u64,
    family_spec: String,
    fonts: Option<Arc<FontPack>>,
    pub(super) store: GlyphStore,
    pub(super) placed: PlacedLabel,
}

impl ThreadTextState {
    fn new() -> Self {
        Self {
            initialized: false,
            font_gen: 0,
            family_spec: String::new(),
            fonts: None,
            store: GlyphStore::new(),
            placed: PlacedLabel::new(64),
        }
    }

    pub(super) fn prepare(&mut self, font_gen: u64, font_family: &str) -> Option<Arc<FontPack>> {
        let trimmed = font_family.trim();
        if !self.initialized || self.font_gen != font_gen || self.family_spec != trimmed {
            self.store.clear();
            self.initialized = true;
            self.font_gen = font_gen;
            self.family_spec.clear();
            self.family_spec.push_str(trimmed);
            self.fonts = load_fonts_for_family(trimmed);
        } else if self.store.total_entries() > MAX_GLYPH_CACHE_ENTRIES {
            self.store.clear();
        }
        self.fonts.clone()
    }
}

thread_local! {
    static THREAD_TEXT_STATE: RefCell<ThreadTextState> = RefCell::new(ThreadTextState::new());
}

#[inline]
pub(super) fn with_thread_text_state<R>(f: impl FnOnce(&mut ThreadTextState) -> R) -> R {
    THREAD_TEXT_STATE.with(|cell| {
        let mut guard = cell.borrow_mut();
        f(&mut guard)
    })
}

#[inline]
pub(super) fn is_printable_ascii(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| (ASCII_MIN..=ASCII_MAX).contains(&b))
}

#[inline]
pub(super) fn is_tick_ascii(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| {
        b.is_ascii_digit()
            || matches!(
                b,
                b'.' | b'-' | b'+' | b'e' | b'E' | b' ' | b',' | b':' | b'%'
            )
    })
}

/// Fast direct-indexed ASCII path for unrotated plain single-line labels without bbox or halo.
///
/// Hoists font face, glyph-ID lookup, and ASCII glyph-page lookup once per label, and skips
/// kerning for tick-digit strings when the font has zero pairwise kerning on tick characters.
/// Preserves exact floating-point accumulation and rounding order for bit-identical output.
pub(super) fn try_render_simple_ascii_unrotated(
    surface: &mut PixelSurface<'_>,
    label: &TextLabel,
    fonts: &FontPack,
    glyph_cache: &mut GlyphStore,
    anchor: (f32, f32),
    px_size: f32,
) -> bool {
    if label.bbox.is_some() || label.italic {
        return false;
    }
    let rot = if label.rotation_deg.is_finite() {
        label.rotation_deg
    } else {
        0.0
    };
    if rot.abs() >= 1e-4 {
        return false;
    }
    let has_halo = label.border_color.is_some_and(|bc| {
        bc.a.is_finite()
            && bc.a > 0.0
            && label.border_width_pt.is_finite()
            && label.border_width_pt > 0.0
    });
    if has_halo {
        return false;
    }
    let bytes = label.text.as_bytes();
    if !is_printable_ascii(bytes) {
        return false;
    }
    let style = if matches!(label.weight, FontWeight::Bold) {
        MathFontStyle::Bold
    } else {
        MathFontStyle::Normal
    };
    let Some((font_slot, font, meta)) = fonts.ascii_meta_for_style(style) else {
        return false;
    };
    if !meta.all_present {
        return false;
    }
    let size_key = (px_size * 16.0).round() as u32;
    let px_bits = px_size.to_bits();
    let Some(page_idx) = glyph_cache.try_get_or_create_ascii_page(font_slot, size_key, px_bits)
    else {
        return false;
    };

    for &b in bytes {
        let ai = (b - ASCII_MIN) as usize;
        let gidx = meta.glyph_ids[ai];
        let _ = glyph_cache.ensure_ascii_glyph(page_idx, ai, font, gidx, px_size);
    }

    let page = glyph_cache.ascii_page(page_idx);
    let exact_px = page.px_bits == px_bits;
    let skip_kern = meta.tick_chars_no_kern && is_tick_ascii(bytes);

    let mut line_w = 0.0_f32;
    let mut prev_idx: Option<u16> = None;
    for &b in bytes {
        let ai = (b - ASCII_MIN) as usize;
        let gidx = meta.glyph_ids[ai];
        if !skip_kern
            && let Some(pidx) = prev_idx
            && let Some(kern) = font.horizontal_kern_indexed(pidx, gidx, px_size)
        {
            line_w += kern;
        }
        let adv = if exact_px {
            page.entries[ai]
                .as_ref()
                .map(|(m, _)| m.advance_width)
                .unwrap_or(0.0)
        } else {
            font.metrics_indexed(gidx, px_size).advance_width
        };
        line_w += adv;
        prev_idx = Some(gidx);
    }

    let mut pen_x = match label.align {
        TextAlign::Left => 0.0,
        TextAlign::Center => -0.5 * line_w,
        TextAlign::Right => -line_w,
    };
    let baseline_y = 0.34 * px_size;
    let ax = anchor.0.round() as i32;
    let ay = anchor.1.round() as i32;
    let ink = InkColor::from_color(label.color, surface.bgra);

    prev_idx = None;
    for &b in bytes {
        let ai = (b - ASCII_MIN) as usize;
        let gidx = meta.glyph_ids[ai];
        if !skip_kern
            && let Some(pidx) = prev_idx
            && let Some(kern) = font.horizontal_kern_indexed(pidx, gidx, px_size)
        {
            pen_x += kern;
        }
        if let Some((metrics, bitmap)) = page.entries[ai].as_ref() {
            if metrics.width > 0 && metrics.height > 0 {
                let gx = (pen_x + metrics.xmin as f32).round() as i32;
                let gy =
                    (baseline_y - (metrics.ymin + metrics.height as i32) as f32).round() as i32;
                blit_glyph_unrotated(
                    surface,
                    MaskView {
                        data: bitmap,
                        width: metrics.width,
                        height: metrics.height,
                    },
                    (ax + gx, ay + gy),
                    ink,
                );
            }
            pen_x += metrics.advance_width;
        }
        prev_idx = Some(gidx);
    }
    true
}
