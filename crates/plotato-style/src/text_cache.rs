//! Bounded thread-local text measurement caches keyed by exact bit representations.
//!
//! Eliminates redundant font lookups, mathtext parsing, and glyph advance loops for
//! repeated tick labels, axis labels, and legend entries while guaranteeing **zero
//! floating-point drift** (exact `u64` float bit equality + exact string equality +
//! `font_registry_generation()` and `CanonicalFontMetricsGuard` invalidation).

use std::cell::RefCell;

const CACHE_SLOTS: usize = 512;
const CACHE_MASK: usize = CACHE_SLOTS - 1;
const MAX_CACHED_TEXT_LEN: usize = 256;
const MAX_CACHED_FAMILY_LEN: usize = 160;

#[inline]
fn fnv1a_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

#[inline]
fn fnv1a_u64(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(0x0000_0100_0000_01B3)
}

#[inline]
fn hash_text_size_key(
    generation: u64,
    flags: u8,
    font_size_bits: u64,
    linespacing_bits: u64,
    font_family: &str,
    text: &str,
) -> usize {
    let mut h = 0xCBF2_9CE4_8422_2325_u64;
    h = fnv1a_u64(h, generation);
    h = fnv1a_u64(h, u64::from(flags));
    h = fnv1a_u64(h, font_size_bits);
    h = fnv1a_u64(h, linespacing_bits);
    h = fnv1a_bytes(h, font_family.as_bytes());
    h = fnv1a_u64(h, 0xFF);
    h = fnv1a_bytes(h, text.as_bytes());
    (h ^ (h >> 16)) as usize & CACHE_MASK
}

#[inline]
fn hash_plain_width_key(
    generation: u64,
    flags: u8,
    font_size_bits: u64,
    font_family: &str,
    text: &str,
) -> usize {
    let mut h = 0xCBF2_9CE4_8422_2325_u64;
    h = fnv1a_u64(h, generation);
    h = fnv1a_u64(h, u64::from(flags));
    h = fnv1a_u64(h, font_size_bits);
    h = fnv1a_bytes(h, font_family.as_bytes());
    h = fnv1a_u64(h, 0xFE);
    h = fnv1a_bytes(h, text.as_bytes());
    (h ^ (h >> 16)) as usize & CACHE_MASK
}

#[derive(Clone, Default)]
struct TextSizeEntry {
    occupied: bool,
    generation: u64,
    flags: u8,
    font_size_bits: u64,
    linespacing_bits: u64,
    font_family: String,
    text: String,
    result: (f64, f64),
}

#[derive(Clone, Default)]
struct PlainWidthEntry {
    occupied: bool,
    generation: u64,
    flags: u8,
    font_size_bits: u64,
    font_family: String,
    text: String,
    result: f64,
}

struct ThreadTextCaches {
    size_table: Vec<TextSizeEntry>,
    plain_table: Vec<PlainWidthEntry>,
}

impl ThreadTextCaches {
    fn new() -> Self {
        Self {
            size_table: vec![TextSizeEntry::default(); CACHE_SLOTS],
            plain_table: vec![PlainWidthEntry::default(); CACHE_SLOTS],
        }
    }
}

thread_local! {
    static TEXT_CACHES: RefCell<ThreadTextCaches> = RefCell::new(ThreadTextCaches::new());
}

#[inline]
fn pack_flags(canonical: bool, bold: bool, italic: bool) -> u8 {
    (u8::from(canonical) << 2) | (u8::from(bold) << 1) | u8::from(italic)
}

/// Look up or compute a styled text bounding box `(width_pt, height_pt)` using the
/// thread-local direct-mapped cache.
#[inline]
pub(crate) fn cached_text_size_styled(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    italic: bool,
    linespacing: f64,
    font_family: &str,
    compute: impl FnOnce() -> (f64, f64),
) -> (f64, f64) {
    if text.len() > MAX_CACHED_TEXT_LEN || font_family.len() > MAX_CACHED_FAMILY_LEN {
        return compute();
    }
    let generation = crate::font_registry_generation();
    let canonical = crate::heros_metrics::is_canonical_metrics_active();
    let flags = pack_flags(canonical, bold, italic);
    let font_size_bits = font_size_pt.to_bits();
    let linespacing_bits = linespacing.to_bits();
    let slot = hash_text_size_key(
        generation,
        flags,
        font_size_bits,
        linespacing_bits,
        font_family,
        text,
    );

    let hit = TEXT_CACHES.with(|cell| {
        let Ok(caches) = cell.try_borrow() else {
            return None;
        };
        let entry = &caches.size_table[slot];
        if entry.occupied
            && entry.generation == generation
            && entry.flags == flags
            && entry.font_size_bits == font_size_bits
            && entry.linespacing_bits == linespacing_bits
            && entry.text == text
            && entry.font_family == font_family
        {
            Some(entry.result)
        } else {
            None
        }
    });
    if let Some(res) = hit {
        return res;
    }

    let res = compute();
    TEXT_CACHES.with(|cell| {
        if let Ok(mut caches) = cell.try_borrow_mut() {
            let entry = &mut caches.size_table[slot];
            entry.occupied = true;
            entry.generation = generation;
            entry.flags = flags;
            entry.font_size_bits = font_size_bits;
            entry.linespacing_bits = linespacing_bits;
            entry.font_family.clear();
            entry.font_family.push_str(font_family);
            entry.text.clear();
            entry.text.push_str(text);
            entry.result = res;
        }
    });
    res
}

/// Look up or compute a plain run width (in points) using the thread-local direct-mapped cache.
#[inline]
pub(crate) fn cached_plain_run_width(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    italic: bool,
    font_family: &str,
    compute: impl FnOnce() -> f64,
) -> f64 {
    if text.len() > MAX_CACHED_TEXT_LEN || font_family.len() > MAX_CACHED_FAMILY_LEN {
        return compute();
    }
    let generation = crate::font_registry_generation();
    let canonical = crate::heros_metrics::is_canonical_metrics_active();
    let flags = pack_flags(canonical, bold, italic);
    let font_size_bits = font_size_pt.to_bits();
    let slot = hash_plain_width_key(generation, flags, font_size_bits, font_family, text);

    let hit = TEXT_CACHES.with(|cell| {
        let Ok(caches) = cell.try_borrow() else {
            return None;
        };
        let entry = &caches.plain_table[slot];
        if entry.occupied
            && entry.generation == generation
            && entry.flags == flags
            && entry.font_size_bits == font_size_bits
            && entry.text == text
            && entry.font_family == font_family
        {
            Some(entry.result)
        } else {
            None
        }
    });
    if let Some(res) = hit {
        return res;
    }

    let res = compute();
    TEXT_CACHES.with(|cell| {
        if let Ok(mut caches) = cell.try_borrow_mut() {
            let entry = &mut caches.plain_table[slot];
            entry.occupied = true;
            entry.generation = generation;
            entry.flags = flags;
            entry.font_size_bits = font_size_bits;
            entry.font_family.clear();
            entry.font_family.push_str(font_family);
            entry.text.clear();
            entry.text.push_str(text);
            entry.result = res;
        }
    });
    res
}
