//! Exact embedded OpenType `hmtx` advance tables for `TeX Gyre Heros` (upem = 1000, no `kern`).
//!
//! Extracted directly from `texgyreheros-{regular,bold,italic,bolditalic}.otf` so default
//! sans-serif layout (`""`, `"TeX Gyre Heros"`, `"sans-serif"`) is 100% bit-for-bit identical
//! across Linux, macOS, Windows, CI runners without `tex-gyre` installed, and `wasm32`.

pub(crate) const HEROS_UPEM: f64 = 1000.0;

pub(crate) const HEROS_REGULAR_ASCII: [i16; 128] = [
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, 278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584,
    278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584,
    556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778,
    722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556,
    556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722,
    500, 500, 500, 334, 260, 334, 584, -1,
];

pub(crate) const HEROS_BOLD_ASCII: [i16; 128] = [
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, 278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584,
    278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584,
    611, 975, 722, 722, 722, 722, 667, 611, 778, 722, 278, 556, 722, 611, 833, 722, 778, 667, 778,
    722, 667, 611, 722, 667, 944, 667, 667, 611, 333, 278, 333, 584, 556, 333, 556, 611, 556, 611,
    556, 333, 611, 611, 278, 278, 556, 278, 889, 611, 611, 611, 611, 389, 556, 333, 611, 556, 778,
    556, 556, 500, 389, 280, 389, 584, -1,
];

pub(crate) const HEROS_ITALIC_ASCII: [i16; 128] = [
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, 278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584,
    278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584,
    556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778,
    722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556,
    556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722,
    500, 500, 500, 334, 260, 334, 584, -1,
];

pub(crate) const HEROS_BOLD_ITALIC_ASCII: [i16; 128] = [
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, 278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584,
    278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584,
    611, 975, 722, 722, 722, 722, 667, 611, 778, 722, 278, 556, 722, 611, 833, 722, 778, 667, 778,
    722, 667, 611, 722, 667, 944, 667, 667, 611, 333, 278, 333, 584, 556, 333, 556, 611, 556, 611,
    556, 333, 611, 611, 278, 278, 556, 278, 889, 611, 611, 611, 611, 389, 556, 333, 611, 556, 778,
    556, 556, 500, 389, 280, 389, 584, -1,
];

mod bold_table;
mod dejavu_table;
mod regular_table;

pub(crate) use bold_table::HEROS_BOLD_NON_ASCII;
pub(crate) use dejavu_table::DEJAVU_FALLBACK_ADVANCES;
pub(crate) use regular_table::HEROS_REGULAR_NON_ASCII;

/// Look up the exact `TeX Gyre Heros` advance in em units for `ch`, returning `None` if `ch` is
/// absent from `TeX Gyre Heros`'s `cmap`.
#[inline]
pub(crate) fn heros_char_advance_em(ch: char, bold: bool, italic: bool) -> Option<f64> {
    let code = ch as u32;
    if code < 128 {
        let table = match (bold, italic) {
            (false, false) => &HEROS_REGULAR_ASCII,
            (true, false) => &HEROS_BOLD_ASCII,
            (false, true) => &HEROS_ITALIC_ASCII,
            (true, true) => &HEROS_BOLD_ITALIC_ASCII,
        };
        let v = table[code as usize];
        return if v >= 0 {
            Some(v as f64 / HEROS_UPEM)
        } else {
            None
        };
    }
    let table = if bold {
        HEROS_BOLD_NON_ASCII
    } else {
        HEROS_REGULAR_NON_ASCII
    };
    table
        .binary_search_by_key(&code, |&(cp, _)| cp)
        .ok()
        .map(|idx| table[idx].1 as f64 / HEROS_UPEM)
}

/// Look up embedded `DejaVu Sans` fallback advance in em units for Greek/math/script characters
/// absent from `TeX Gyre Heros` (used on `wasm32`, fontless hosts, or under
/// [`CanonicalFontMetricsGuard`]).
#[inline]
pub(crate) fn dejavu_fallback_char_advance_em(ch: char) -> Option<f64> {
    let code = ch as u32;
    DEJAVU_FALLBACK_ADVANCES
        .binary_search_by_key(&code, |&(cp, _)| cp)
        .ok()
        .map(|idx| DEJAVU_FALLBACK_ADVANCES[idx].1 as f64 / 10000.0)
}

use std::cell::Cell;

thread_local! {
    static CANONICAL_METRICS_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Scoped thread-local test guard that forces deterministic, host-independent canonical OpenType
/// metrics (embedded `TeX Gyre Heros` + embedded `DejaVu Sans` Greek/math fallback, never reading
/// host `/usr/share/fonts`) so cross-OS SVG hash baselines remain bit-for-bit identical across CI
/// runners regardless of installed system fonts without affecting parallel test threads.
#[doc(hidden)]
pub struct CanonicalFontMetricsGuard {
    _private: std::marker::PhantomData<*const ()>,
}

impl CanonicalFontMetricsGuard {
    /// Activate canonical embedded metrics on the current thread for the lifetime of this guard.
    pub fn enter() -> Self {
        CANONICAL_METRICS_DEPTH.with(|depth| depth.set(depth.get().saturating_add(1)));
        Self {
            _private: std::marker::PhantomData,
        }
    }
}

impl Drop for CanonicalFontMetricsGuard {
    fn drop(&mut self) {
        CANONICAL_METRICS_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
    }
}

#[inline]
pub(crate) fn is_canonical_metrics_active() -> bool {
    CANONICAL_METRICS_DEPTH.with(|depth| depth.get() > 0)
}

/// Measure `text` purely from the embedded canonical OpenType tables (zero host disk font access).
pub(crate) fn measure_canonical_width(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    italic: bool,
    font_family: &str,
) -> f64 {
    if text.is_empty() || !font_size_pt.is_finite() || font_size_pt <= 0.0 {
        return 0.0;
    }
    let scale = crate::font_family_width_scale(font_family);
    let bold_fallback = if bold { 1.06 } else { 1.0 };
    let mut total_em = 0.0_f64;
    for ch in text.chars() {
        if crate::mathtext::is_combining_mark(ch) {
            continue;
        }
        if let Some(adv) = heros_char_advance_em(ch, bold, italic) {
            total_em += adv * scale;
        } else if let Some(adv) = dejavu_fallback_char_advance_em(ch) {
            total_em += adv * scale;
        } else {
            total_em += crate::heuristic_char_advance_em(ch) * bold_fallback * scale;
        }
    }
    total_em * font_size_pt
}
