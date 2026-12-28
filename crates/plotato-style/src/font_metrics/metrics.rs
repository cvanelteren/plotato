//! Zero-copy TrueType/OpenType glyph advance & kerning measurement backed by the shared
//! `fontdb` database caches in [`super::db`].

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, OnceLock, RwLock};

use super::db::{
    FALLBACK_CJK_CANDIDATES, FAST_MATH_FONT_PATHS, SANS_CANDIDATES, fast_system_font_db,
    is_default_sans_stack, load_best_sans_with, load_fallback_math_with, load_fallback_sans_with,
    load_family_spec_ordered_with, query_family_with, registered_font_db, system_font_db,
};
use crate::mathtext::is_combining_mark;

/// Cached zero-copy glyph advance and vertical metrics for a single OpenType/TrueType face.
pub struct CachedFontMetrics {
    data: Arc<Vec<u8>>,
    face_index: u32,
    pub units_per_em: f64,
    pub ascender: f64,
    pub descender: f64,
    pub line_gap: f64,
    /// Precomputed horizontal advance in em units for ASCII codepoints `0..128`.
    /// Negative (`-1.0`) indicates the glyph is missing in this face.
    ascii_advances: [f64; 128],
    ascii_gids: [u16; 128],
    has_kern_table: bool,
    non_ascii_cache: RwLock<HashMap<char, Option<(u16, f64)>>>,
}

impl CachedFontMetrics {
    /// Parse zero-copy OpenType/TrueType metrics from `data` at `face_index`.
    pub fn from_bytes(data: Arc<Vec<u8>>, face_index: u32) -> Option<Self> {
        let face = ttf_parser::Face::parse(&data, face_index).ok()?;
        let upem = face.units_per_em() as f64;
        if !upem.is_finite() || upem <= 0.0 {
            return None;
        }
        let inv_upem = 1.0 / upem;
        let ascender = face.ascender() as f64 * inv_upem;
        let descender = face.descender() as f64 * inv_upem;
        let line_gap = face.line_gap() as f64 * inv_upem;
        let mut ascii_advances = [-1.0_f64; 128];
        let mut ascii_gids = [0_u16; 128];
        for code in 0u8..128u8 {
            let ch = code as char;
            if let Some(gid) = face.glyph_index(ch)
                && let Some(adv) = face.glyph_hor_advance(gid)
            {
                ascii_advances[code as usize] = adv as f64 * inv_upem;
                ascii_gids[code as usize] = gid.0;
            }
        }
        let has_kern_table = face.tables().kern.is_some_and(|kern| {
            kern.subtables
                .into_iter()
                .any(|sub| sub.horizontal && !sub.variable)
        });

        Some(Self {
            data,
            face_index,
            units_per_em: upem,
            ascender,
            descender,
            line_gap,
            ascii_advances,
            ascii_gids,
            has_kern_table,
            non_ascii_cache: RwLock::new(HashMap::new()),
        })
    }

    /// Look up `(glyph_id, advance_em)` for `ch`, returning `None` if this face lacks a glyph.
    #[inline]
    pub fn glyph_info(&self, ch: char) -> Option<(u16, f64)> {
        let code = ch as u32;
        if code < 128 {
            let adv = self.ascii_advances[code as usize];
            if adv >= 0.0 {
                return Some((self.ascii_gids[code as usize], adv));
            }
            return None;
        }

        if let Some(cached) = self
            .non_ascii_cache
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&ch)
            .copied()
        {
            return cached;
        }

        let looked_up = ttf_parser::Face::parse(&self.data, self.face_index)
            .ok()
            .and_then(|face| {
                let gid = face.glyph_index(ch)?;
                let adv = face.glyph_hor_advance(gid)?;
                Some((gid.0, adv as f64 / self.units_per_em))
            });

        self.non_ascii_cache
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(ch, looked_up);
        looked_up
    }

    /// Measure the exact horizontal advance width of a single plain string `text` at `font_size_pt`
    /// using this face, consulting optional `fallback_sans` and `fallback_math` faces when a glyph
    /// is missing from the primary face.
    pub fn measure_text_width(&self, text: &str, font_size_pt: f64) -> f64 {
        if text.is_empty() || !font_size_pt.is_finite() || font_size_pt <= 0.0 {
            return 0.0;
        }

        if text.is_ascii() && !self.has_kern_table {
            let mut total_em = 0.0_f64;
            for &b in text.as_bytes() {
                let adv = self.ascii_advances[b as usize];
                if adv >= 0.0 {
                    total_em += adv;
                } else {
                    total_em += fallback_char_advance_em(b as char);
                }
            }
            return total_em * font_size_pt;
        }

        let primary_face = if self.has_kern_table {
            ttf_parser::Face::parse(&self.data, self.face_index).ok()
        } else {
            None
        };
        let inv_upem = 1.0 / self.units_per_em;

        let mut total_em = 0.0_f64;
        let mut prev: Option<(u8, u16)> = None;
        let mut fb_sans_opt: Option<Option<Arc<CachedFontMetrics>>> = None;
        let mut fb_math_opt: Option<Option<Arc<CachedFontMetrics>>> = None;

        for ch in text.chars() {
            if is_combining_mark(ch) {
                continue;
            }

            if let Some((gid, adv_em)) = self.glyph_info(ch) {
                if let (Some((0, prev_gid)), Some(face)) = (prev, primary_face.as_ref()) {
                    total_em += kern_pair_units(face, prev_gid, gid) as f64 * inv_upem;
                }
                total_em += adv_em;
                prev = Some((0, gid));
                continue;
            }

            let fb_sans = fb_sans_opt.get_or_insert_with(fallback_sans_metrics);
            if let Some(fb) = fb_sans.as_deref()
                && let Some((gid, adv_em)) = fb.glyph_info(ch)
            {
                total_em += adv_em;
                prev = Some((1, gid));
                continue;
            }

            let fb_math = fb_math_opt.get_or_insert_with(fallback_math_metrics);
            if let Some(fb) = fb_math.as_deref()
                && let Some((gid, adv_em)) = fb.glyph_info(ch)
            {
                total_em += adv_em;
                prev = Some((2, gid));
                continue;
            }

            if !ch.is_ascii()
                && let Some(fb_cjk) = fallback_cjk_metrics_for_char(ch)
                && let Some((gid, adv_em)) = fb_cjk.glyph_info(ch)
            {
                total_em += adv_em;
                prev = Some((3, gid));
                continue;
            }

            if let Some(adv_em) = crate::heros_metrics::dejavu_fallback_char_advance_em(ch) {
                total_em += adv_em;
                prev = None;
                continue;
            }

            total_em += fallback_char_advance_em(ch);
            prev = None;
        }

        total_em * font_size_pt
    }
}

#[inline]
fn kern_pair_units(face: &ttf_parser::Face<'_>, left_gid: u16, right_gid: u16) -> i16 {
    let Some(kern) = face.tables().kern else {
        return 0;
    };
    let lg = ttf_parser::GlyphId(left_gid);
    let rg = ttf_parser::GlyphId(right_gid);
    for sub in kern.subtables {
        if sub.horizontal
            && !sub.variable
            && let Some(val) = sub.glyphs_kerning(lg, rg)
        {
            return val;
        }
    }
    0
}

#[inline]
fn fallback_char_advance_em(ch: char) -> f64 {
    if crate::is_cjk_wide_char(ch) {
        return 1.0;
    }
    if matches!(ch as u32, 0xFF61..=0xFFDC) {
        return 0.5;
    }
    match ch {
        'i' | 'l' | 'I' | '!' | '|' | '.' | ',' | ':' | ';' | '\'' => 0.28,
        'f' | 'j' | 'r' | 't' | '(' | ')' | '[' | ']' | '-' => 0.36,
        ' ' => 0.28,
        '°' | '¹' | '²' | '³' | '⁰'..='ⁿ' | '₀'..='ₜ' => 0.38,
        'm' | 'w' | 'M' | 'W' => 0.84,
        'A'..='Z' => 0.68,
        '0'..='9' => 0.56,
        _ => 0.55,
    }
}

type MetricsCacheMap = HashMap<(u64, String, bool, bool), Option<Arc<CachedFontMetrics>>>;

static METRICS_CACHE: OnceLock<RwLock<MetricsCacheMap>> = OnceLock::new();
static FALLBACK_SANS_CACHE: OnceLock<Option<Arc<CachedFontMetrics>>> = OnceLock::new();
static FALLBACK_MATH_CACHE: OnceLock<Option<Arc<CachedFontMetrics>>> = OnceLock::new();
static FALLBACK_CJK_FACES: OnceLock<Vec<Arc<CachedFontMetrics>>> = OnceLock::new();
static FALLBACK_CHAR_METRICS_CACHE: OnceLock<
    RwLock<HashMap<char, Option<Arc<CachedFontMetrics>>>>,
> = OnceLock::new();

const TLS_CUSTOM_CACHE_CAP: usize = 32;

#[derive(Default)]
struct ThreadMetricsCache {
    /// Cached default sans-serif metrics (`generation == 0`) indexed by `(bold << 1) | italic`.
    default_sans: [Option<Option<Arc<CachedFontMetrics>>>; 4],
    /// Generation associated with `custom_entries`.
    custom_gen: u64,
    /// Small bounded cache for non-default font stacks or custom-registered font generations.
    custom_entries: Vec<(String, bool, bool, Option<Arc<CachedFontMetrics>>)>,
}

thread_local! {
    static TLS_METRICS_CACHE: RefCell<ThreadMetricsCache> =
        RefCell::new(ThreadMetricsCache::default());
}

fn try_load_metrics_from_db(
    db: &fontdb::Database,
    id: fontdb::ID,
) -> Option<Arc<CachedFontMetrics>> {
    db.with_face_data(id, |bytes, index| {
        let owned = Arc::new(bytes.to_vec());
        CachedFontMetrics::from_bytes(owned, index).map(Arc::new)
    })
    .flatten()
}

fn fallback_sans_metrics() -> Option<Arc<CachedFontMetrics>> {
    FALLBACK_SANS_CACHE
        .get_or_init(|| load_fallback_sans_with(None, true, try_load_metrics_from_db))
        .clone()
}

fn fallback_math_metrics() -> Option<Arc<CachedFontMetrics>> {
    FALLBACK_MATH_CACHE
        .get_or_init(|| {
            for &path_str in FAST_MATH_FONT_PATHS {
                let path = Path::new(path_str);
                if path.is_file()
                    && let Ok(bytes) = std::fs::read(path)
                    && let Some(m) = CachedFontMetrics::from_bytes(Arc::new(bytes), 0)
                {
                    return Some(Arc::new(m));
                }
            }
            load_fallback_math_with(try_load_metrics_from_db)
        })
        .clone()
}

fn fallback_cjk_faces() -> &'static [Arc<CachedFontMetrics>] {
    FALLBACK_CJK_FACES.get_or_init(|| {
        let sys_db = system_font_db();
        let mut faces = Vec::new();
        for &cand in FALLBACK_CJK_CANDIDATES {
            if let Some(m) = query_family_with(
                sys_db,
                cand,
                fontdb::Weight::NORMAL,
                fontdb::Style::Normal,
                try_load_metrics_from_db,
            ) {
                faces.push(m);
            }
        }
        faces
    })
}

/// Find a cached system fallback face that covers `ch` (checking curated CJK candidates first,
/// then scanning the system font database lazily for any remaining multilingual script).
fn fallback_cjk_metrics_for_char(ch: char) -> Option<Arc<CachedFontMetrics>> {
    let cache = FALLBACK_CHAR_METRICS_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Some(cached) = cache
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&ch)
        .cloned()
    {
        return cached;
    }

    let mut found = None;
    for face in fallback_cjk_faces() {
        if face.glyph_info(ch).is_some() {
            found = Some(Arc::clone(face));
            break;
        }
    }
    if found.is_none() {
        let sys_db = system_font_db();
        for face in sys_db.faces() {
            if face.style != fontdb::Style::Normal {
                continue;
            }
            let has_glyph = sys_db
                .with_face_data(face.id, |bytes, idx| {
                    ttf_parser::Face::parse(bytes, idx)
                        .ok()
                        .and_then(|f| f.glyph_index(ch))
                        .is_some()
                })
                .unwrap_or(false);
            if has_glyph && let Some(m) = try_load_metrics_from_db(sys_db, face.id) {
                found = Some(m);
                break;
            }
        }
    }

    cache
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(ch, found.clone());
    found
}

/// Resolve and cache [`CachedFontMetrics`] for `(font_family, bold, italic)`.
pub fn resolve_font_metrics(
    font_family: &str,
    bold: bool,
    italic: bool,
) -> Option<Arc<CachedFontMetrics>> {
    let generation = crate::font_registry_generation();
    let trimmed = font_family.trim();
    let use_fast_default = is_default_sans_stack(trimmed);

    // Fast thread-local hit path: zero String allocation, zero RwLock contention.
    if use_fast_default && generation == 0 {
        let slot = (usize::from(bold) << 1) | usize::from(italic);
        if let Some(hit) = TLS_METRICS_CACHE.with(|cell| {
            cell.try_borrow()
                .ok()
                .and_then(|c| c.default_sans[slot].clone())
        }) {
            return hit;
        }
        let resolved =
            resolve_font_metrics_global(generation, trimmed, use_fast_default, bold, italic);
        TLS_METRICS_CACHE.with(|cell| {
            if let Ok(mut c) = cell.try_borrow_mut() {
                c.default_sans[slot] = Some(resolved.clone());
            }
        });
        return resolved;
    }

    if let Some(hit) = TLS_METRICS_CACHE.with(|cell| {
        cell.try_borrow().ok().and_then(|c| {
            if c.custom_gen != generation {
                return None;
            }
            c.custom_entries
                .iter()
                .find(|(fam, b, it, _)| *b == bold && *it == italic && fam == trimmed)
                .map(|(_, _, _, m)| m.clone())
        })
    }) {
        return hit;
    }

    let resolved = resolve_font_metrics_global(generation, trimmed, use_fast_default, bold, italic);
    TLS_METRICS_CACHE.with(|cell| {
        if let Ok(mut c) = cell.try_borrow_mut() {
            if c.custom_gen != generation {
                c.custom_entries.clear();
                c.custom_gen = generation;
            }
            if c.custom_entries.len() >= TLS_CUSTOM_CACHE_CAP {
                c.custom_entries.remove(0);
            }
            c.custom_entries
                .push((trimmed.to_string(), bold, italic, resolved.clone()));
        }
    });
    resolved
}

fn resolve_font_metrics_global(
    generation: u64,
    trimmed: &str,
    use_fast_default: bool,
    bold: bool,
    italic: bool,
) -> Option<Arc<CachedFontMetrics>> {
    let first_tok = trimmed
        .split(',')
        .next()
        .unwrap_or("")
        .trim()
        .trim_matches(|c| c == '\'' || c == '"');
    let cache_family = if use_fast_default && generation == 0 {
        String::new()
    } else {
        trimmed.to_string()
    };

    let key = (generation, cache_family, bold, italic);
    let cache_lock = METRICS_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Some(cached) = cache_lock
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .cloned()
    {
        return cached;
    }

    let weight = if bold {
        fontdb::Weight::BOLD
    } else {
        fontdb::Weight::NORMAL
    };
    let style = if italic {
        fontdb::Style::Italic
    } else {
        fontdb::Style::Normal
    };

    let user_db_arc = if generation > 0 {
        Some(registered_font_db(generation))
    } else {
        None
    };
    let user_db = user_db_arc.as_deref().filter(|db| !db.is_empty());
    let fast_db = fast_system_font_db();

    let resolved = if use_fast_default {
        let mut found = None;
        if !first_tok.is_empty() && !first_tok.eq_ignore_ascii_case("sans-serif") {
            if let Some(udb) = user_db {
                found = query_family_with(udb, first_tok, weight, style, try_load_metrics_from_db);
            }
            if found.is_none() && !fast_db.is_empty() {
                found =
                    query_family_with(fast_db, first_tok, weight, style, try_load_metrics_from_db);
            }
        }
        if found.is_none() {
            for &cand in SANS_CANDIDATES {
                if let Some(udb) = user_db
                    && let Some(m) =
                        query_family_with(udb, cand, weight, style, try_load_metrics_from_db)
                {
                    found = Some(m);
                    break;
                }
                if !fast_db.is_empty()
                    && let Some(m) =
                        query_family_with(fast_db, cand, weight, style, try_load_metrics_from_db)
                {
                    found = Some(m);
                    break;
                }
            }
        }
        if found.is_none()
            && let Some(udb) = user_db
        {
            found = load_best_sans_with(udb, weight, style, try_load_metrics_from_db);
        }
        if found.is_none() && !fast_db.is_empty() {
            found = load_best_sans_with(fast_db, weight, style, try_load_metrics_from_db);
        }
        if found.is_none() {
            found = load_best_sans_with(system_font_db(), weight, style, try_load_metrics_from_db);
        }
        found
    } else {
        let mut found = load_family_spec_ordered_with(
            user_db,
            Some(fast_db),
            trimmed,
            weight,
            style,
            try_load_metrics_from_db,
        );
        if found.is_none() {
            if !fast_db.is_empty() {
                found = load_best_sans_with(fast_db, weight, style, try_load_metrics_from_db);
            }
            if found.is_none() {
                found =
                    load_best_sans_with(system_font_db(), weight, style, try_load_metrics_from_db);
            }
        }
        found
    };

    cache_lock
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, resolved.clone());
    resolved
}

/// Measure `text` purely from the embedded `TeX Gyre Heros` OpenType `hmtx` advance table
/// (upem = 1000, no `kern`), consulting embedded `DejaVu Sans` fallback advances for codepoints
/// absent from `TeX Gyre Heros` (zero host disk font access).
pub fn measure_embedded_heros_width(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    italic: bool,
) -> f64 {
    crate::heros_metrics::measure_canonical_width(text, font_size_pt, bold, italic, "")
}

/// Measure the exact real glyph width (in points) of a plain text run using `ttf-parser`,
/// matching the exact resolved host font face rendered by CPU (`cpu.rs`), PDF (`font.rs`),
/// and WGPU (`text.rs`).
pub fn measure_plain_run_width_real(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    italic: bool,
    font_family: &str,
) -> Option<f64> {
    if text.is_empty() || !font_size_pt.is_finite() || font_size_pt <= 0.0 {
        return Some(0.0);
    }
    if let Some(metrics) = resolve_font_metrics(font_family, bold, italic) {
        return Some(metrics.measure_text_width(text, font_size_pt));
    }
    Some(crate::heros_metrics::measure_canonical_width(
        text,
        font_size_pt,
        bold,
        italic,
        font_family,
    ))
}
