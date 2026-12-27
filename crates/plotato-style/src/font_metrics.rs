//! Fast, zero-copy TrueType/OpenType glyph advance & kerning metrics via `fontdb` + `ttf-parser`.
//!
//! - Uses direct fast paths (`FAST_FONT_GROUPS`) for default sans-serif families so cold startup
//!   stays `< 1 ms` without scanning `/usr/share/fonts`.
//! - Respects runtime-registered custom fonts (`registered_font_paths` / `registered_font_bytes`,
//!   invalidated via `font_registry_generation()`) ahead of system fonts.
//! - Resolves comma-separated CSS/rc font stacks strictly in requested token order across
//!   `user_db -> fast_db -> lazy system_font_db()`.
//! - Precomputes an ASCII `[f64; 128]` advance table once per loaded face (~10 µs) and caches
//!   non-ASCII Unicode/Greek/Math/CJK glyph advances with automatic fallback font lookup.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, OnceLock, RwLock};

use crate::mathtext::is_combining_mark;

/// Known fast on-disk font groups (matching `plotato-render-wgpu`'s `FAST_FONT_GROUPS`) so default
/// sans-serif metrics initialize in `< 1 ms` without walking the full OS font directory tree.
pub const FAST_FONT_GROUPS: &[&[&str]] = &[
    // TeX Gyre Heros (Plotato's primary default sans-serif)
    &[
        "/usr/share/fonts/tex-gyre/texgyreheros-regular.otf",
        "/usr/share/fonts/tex-gyre/texgyreheros-bold.otf",
        "/usr/share/fonts/tex-gyre/texgyreheros-italic.otf",
        "/usr/share/fonts/tex-gyre/texgyreheros-bolditalic.otf",
    ],
    &[
        "/usr/share/fonts/opentype/tex-gyre/texgyreheros-regular.otf",
        "/usr/share/fonts/opentype/tex-gyre/texgyreheros-bold.otf",
        "/usr/share/fonts/opentype/tex-gyre/texgyreheros-italic.otf",
        "/usr/share/fonts/opentype/tex-gyre/texgyreheros-bolditalic.otf",
    ],
    // DejaVu Sans (broad Unicode / Greek / math glyph coverage)
    &[
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Oblique.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-BoldOblique.ttf",
    ],
    &[
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
    ],
    &[
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Oblique.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-BoldOblique.ttf",
    ],
    &[
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
    ],
    // Liberation Sans (metric-compatible Helvetica/Arial + Greek/math)
    &[
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Italic.ttf",
        "/usr/share/fonts/liberation/LiberationSans-BoldItalic.ttf",
    ],
    &[
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
    ],
    // Noto Sans fallback
    &[
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
    ],
    &[
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    ],
    // macOS system fonts
    &[
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ],
    // Windows system fonts
    &[
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\ariali.ttf",
        r"C:\Windows\Fonts\arialbi.ttf",
    ],
];

/// Fast on-disk paths for mathematical symbol fonts covering Unicode Mathematical Alphanumeric
/// Symbols (`𝔸..ℤ`, `𝒜..𝒵`), loaded lazily only when a primary/sans font lacks a glyph.
pub const FAST_MATH_FONT_PATHS: &[&str] = &[
    "/usr/share/fonts/TTF/DejaVuMathTeXGyre.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuMathTeXGyre.ttf",
    "/usr/share/fonts/tex-gyre-math/texgyretermes-math.otf",
    "/usr/share/fonts/opentype/tex-gyre-math/texgyretermes-math.otf",
    "/usr/share/fonts/OTF/STIXTwoMath-Regular.otf",
    "/usr/share/fonts/opentype/stix/STIXTwoMath-Regular.otf",
    "/usr/share/fonts/noto/NotoSansMath-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMath-Regular.ttf",
    "/usr/share/fonts/noto/NotoSansSymbols2-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansSymbols2-Regular.ttf",
    "/usr/share/fonts/noto/NotoSansSymbols-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansSymbols-Regular.ttf",
    "/System/Library/Fonts/Supplemental/STIXGeneral.otf",
    r"C:\Windows\Fonts\cambria.ttc",
];

const SANS_CANDIDATES: &[&str] = &[
    "TeX Gyre Heros",
    "DejaVu Sans",
    "Helvetica",
    "Arial",
    "Liberation Sans",
    "Noto Sans",
    "Nimbus Sans",
];

const SERIF_CANDIDATES: &[&str] = &[
    "STIXGeneral",
    "STIX Two Text",
    "DejaVu Serif",
    "Liberation Serif",
    "Noto Serif",
    "TeX Gyre Termes",
    "Times New Roman",
    "Times",
    "Nimbus Roman",
    "Georgia",
];

const MONO_CANDIDATES: &[&str] = &[
    "DejaVu Sans Mono",
    "Liberation Mono",
    "Noto Sans Mono",
    "JetBrains Mono",
    "Courier New",
    "Nimbus Mono PS",
];

const FALLBACK_SANS_CANDIDATES: &[&str] =
    &["DejaVu Sans", "Noto Sans", "FreeSans", "Liberation Sans"];

const FALLBACK_MATH_CANDIDATES: &[&str] = &[
    "DejaVu Math TeX Gyre",
    "TeX Gyre Termes Math",
    "STIX Two Math",
    "STIXGeneral",
    "Noto Sans Math",
    "Noto Sans Symbols 2",
    "Noto Sans Symbols",
    "Cambria Math",
];

/// Curated cross-platform CJK / East Asian fallback font families checked before dynamic
/// system font scanning.
pub const FALLBACK_CJK_CANDIDATES: &[&str] = &[
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Noto Sans CJK KR",
    "Noto Sans CJK TC",
    "Source Han Sans SC",
    "Source Han Sans JP",
    "Source Han Sans KR",
    "IBM Plex Sans JP",
    "IBM Plex Sans KR",
    "IBM Plex Sans TC",
    "WenQuanYi Micro Hei",
    "WenQuanYi Zen Hei",
    "Droid Sans Fallback",
    "NanumSquare",
    "NanumSquare_ac",
    "NanumGothic",
    "M+ 2p",
    "M+ 1p",
    "Hiragino Sans",
    "Hiragino Kaku Gothic ProN",
    "PingFang SC",
    "PingFang TC",
    "Yu Gothic",
    "Meiryo",
    "Microsoft YaHei",
    "SimHei",
    "Malgun Gothic",
    "IPAexGothic",
    "TakaoGothic",
    "Sarasa Gothic SC",
    "AR PL UMing CN",
];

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
            if let Some(gid) = face.glyph_index(ch) {
                if let Some(adv) = face.glyph_hor_advance(gid) {
                    ascii_advances[code as usize] = adv as f64 * inv_upem;
                    ascii_gids[code as usize] = gid.0;
                }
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

        // Fast ASCII path when no kerning table is present (zero Face::parse calls).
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
        // Track (source_slot, gid) for kerning: 0 = primary, 1 = fallback_sans, 2 = fallback_math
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
        if sub.horizontal && !sub.variable {
            if let Some(val) = sub.glyphs_kerning(lg, rg) {
                return val;
            }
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
type RegisteredFontDbCache = RwLock<Option<(u64, Arc<fontdb::Database>)>>;

static FAST_SYS_DB: OnceLock<fontdb::Database> = OnceLock::new();
static FULL_SYS_DB: OnceLock<fontdb::Database> = OnceLock::new();
static REGISTERED_DB: OnceLock<RegisteredFontDbCache> = OnceLock::new();
static METRICS_CACHE: OnceLock<RwLock<MetricsCacheMap>> = OnceLock::new();
static FALLBACK_SANS_CACHE: OnceLock<Option<Arc<CachedFontMetrics>>> = OnceLock::new();
static FALLBACK_MATH_CACHE: OnceLock<Option<Arc<CachedFontMetrics>>> = OnceLock::new();
static FALLBACK_CJK_FACES: OnceLock<Vec<Arc<CachedFontMetrics>>> = OnceLock::new();
static FALLBACK_CHAR_METRICS_CACHE: OnceLock<
    RwLock<HashMap<char, Option<Arc<CachedFontMetrics>>>>,
> = OnceLock::new();

fn fast_system_font_db() -> &'static fontdb::Database {
    FAST_SYS_DB.get_or_init(|| {
        let mut db = fontdb::Database::new();
        let mut loaded_groups = 0usize;
        for group in FAST_FONT_GROUPS {
            let mut group_loaded = false;
            for &path_str in *group {
                let path = Path::new(path_str);
                if path.is_file() && db.load_font_file(path).is_ok() {
                    group_loaded = true;
                }
            }
            if group_loaded {
                loaded_groups += 1;
                // Load up to two groups (primary sans + DejaVu Sans Unicode fallback) in < 1 ms.
                if loaded_groups >= 2 {
                    break;
                }
            }
        }
        db
    })
}

fn system_font_db() -> &'static fontdb::Database {
    FULL_SYS_DB.get_or_init(|| {
        let mut db = fontdb::Database::new();
        db.load_system_fonts();
        db
    })
}

fn registered_font_db(generation: u64) -> Arc<fontdb::Database> {
    let lock = REGISTERED_DB.get_or_init(|| RwLock::new(None));
    if let Some((cached_gen, cached_db)) = lock.read().unwrap_or_else(|e| e.into_inner()).as_ref()
        && *cached_gen == generation
    {
        return Arc::clone(cached_db);
    }

    let mut guard = lock.write().unwrap_or_else(|e| e.into_inner());
    if let Some((cached_gen, cached_db)) = guard.as_ref()
        && *cached_gen == generation
    {
        return Arc::clone(cached_db);
    }

    let mut db = fontdb::Database::new();
    for path in crate::registered_font_paths() {
        let _ = db.load_font_file(&path);
    }
    for (_name, bytes) in crate::registered_font_bytes() {
        db.load_font_source(fontdb::Source::Binary(bytes));
    }
    let db = Arc::new(db);
    *guard = Some((generation, Arc::clone(&db)));
    db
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

fn query_family_metrics(
    db: &fontdb::Database,
    family: &str,
    weight: fontdb::Weight,
    style: fontdb::Style,
) -> Option<Arc<CachedFontMetrics>> {
    let query = fontdb::Query {
        families: &[fontdb::Family::Name(family)],
        weight,
        stretch: fontdb::Stretch::Normal,
        style,
    };
    if let Some(id) = db.query(&query)
        && let Some(m) = try_load_metrics_from_db(db, id)
    {
        return Some(m);
    }

    // Also try Oblique when Italic is requested (e.g., DejaVu Sans uses Oblique).
    if style == fontdb::Style::Italic {
        let q_oblique = fontdb::Query {
            families: &[fontdb::Family::Name(family)],
            weight,
            stretch: fontdb::Stretch::Normal,
            style: fontdb::Style::Oblique,
        };
        if let Some(id) = db.query(&q_oblique)
            && let Some(m) = try_load_metrics_from_db(db, id)
        {
            return Some(m);
        }
    }

    let mut fallback_style_match: Option<fontdb::ID> = None;
    let mut fallback_normal: Option<fontdb::ID> = None;
    let mut fallback_any: Option<fontdb::ID> = None;
    for face in db.faces() {
        let matches_family = face
            .families
            .iter()
            .any(|(name, _)| name.eq_ignore_ascii_case(family));
        if !matches_family {
            continue;
        }
        let style_ok = face.style == style
            || (style == fontdb::Style::Italic && face.style == fontdb::Style::Oblique);
        if style_ok && face.weight == weight {
            if let Some(m) = try_load_metrics_from_db(db, face.id) {
                return Some(m);
            }
        }
        if fallback_style_match.is_none() && style_ok {
            fallback_style_match = Some(face.id);
        }
        if fallback_normal.is_none() && face.style == fontdb::Style::Normal {
            fallback_normal = Some(face.id);
        }
        if fallback_any.is_none() {
            fallback_any = Some(face.id);
        }
    }
    for cand in [fallback_style_match, fallback_normal, fallback_any] {
        if let Some(id) = cand
            && let Some(m) = try_load_metrics_from_db(db, id)
        {
            return Some(m);
        }
    }
    None
}

fn load_best_sans_metrics(
    db: &fontdb::Database,
    weight: fontdb::Weight,
    style: fontdb::Style,
) -> Option<Arc<CachedFontMetrics>> {
    for &family in SANS_CANDIDATES {
        if let Some(m) = query_family_metrics(db, family, weight, style) {
            return Some(m);
        }
    }
    let q = fontdb::Query {
        families: &[fontdb::Family::SansSerif],
        weight,
        stretch: fontdb::Stretch::Normal,
        style,
    };
    if let Some(id) = db.query(&q)
        && let Some(m) = try_load_metrics_from_db(db, id)
    {
        return Some(m);
    }
    for face in db.faces() {
        if let Some(m) = try_load_metrics_from_db(db, face.id) {
            return Some(m);
        }
    }
    None
}

fn load_single_token_in_db(
    db: &fontdb::Database,
    tok: &str,
    weight: fontdb::Weight,
    style: fontdb::Style,
) -> Option<Arc<CachedFontMetrics>> {
    let query_generic =
        |generic: fontdb::Family<'_>, candidates: &[&str]| -> Option<Arc<CachedFontMetrics>> {
            for &cand in candidates {
                if let Some(m) = query_family_metrics(db, cand, weight, style) {
                    return Some(m);
                }
            }
            let q = fontdb::Query {
                families: &[generic],
                weight,
                stretch: fontdb::Stretch::Normal,
                style,
            };
            db.query(&q).and_then(|id| try_load_metrics_from_db(db, id))
        };

    match tok.to_ascii_lowercase().as_str() {
        "serif" => query_generic(fontdb::Family::Serif, SERIF_CANDIDATES),
        "sans-serif" | "sans" | "sans serif" => {
            query_generic(fontdb::Family::SansSerif, SANS_CANDIDATES)
        }
        "monospace" | "mono" => query_generic(fontdb::Family::Monospace, MONO_CANDIDATES),
        _ => query_family_metrics(db, tok, weight, style),
    }
}

#[inline]
fn is_default_sans_token(tok: &str) -> bool {
    tok.is_empty()
        || tok.eq_ignore_ascii_case("TeX Gyre Heros")
        || tok.eq_ignore_ascii_case("sans-serif")
        || tok.eq_ignore_ascii_case("Helvetica")
        || tok.eq_ignore_ascii_case("Arial")
}

/// Returns `true` only when `trimmed` is empty, a single default sans token, or a pure default
/// sans fallback stack (e.g. Plotato's default `"TeX Gyre Heros, DejaVu Sans, Helvetica, Arial, sans-serif"`).
///
/// Any explicit stack containing a non-default backup token (such as `"Arial, DejaVu Sans Mono"`
/// or `"TeX Gyre Heros, DejaVu Sans Mono"`) returns `false` so missing primary tokens advance to
/// the caller's explicit fallback token instead of hitting the shared default-sans fast path.
fn is_default_sans_stack(trimmed: &str) -> bool {
    if trimmed.is_empty() {
        return true;
    }
    let mut saw_any = false;
    for (idx, raw) in trimmed.split(',').enumerate() {
        let tok = raw.trim().trim_matches(|c| c == '\'' || c == '"');
        if tok.is_empty() {
            continue;
        }
        saw_any = true;
        if idx == 0 {
            if !is_default_sans_token(tok) {
                return false;
            }
        } else if !is_default_sans_token(tok) && !tok.eq_ignore_ascii_case("DejaVu Sans") {
            return false;
        }
    }
    saw_any || trimmed.is_empty()
}

fn fallback_sans_metrics() -> Option<Arc<CachedFontMetrics>> {
    FALLBACK_SANS_CACHE
        .get_or_init(|| {
            let fast_db = fast_system_font_db();
            for &cand in FALLBACK_SANS_CANDIDATES {
                if let Some(m) = query_family_metrics(
                    fast_db,
                    cand,
                    fontdb::Weight::NORMAL,
                    fontdb::Style::Normal,
                ) {
                    return Some(m);
                }
            }
            let sys_db = system_font_db();
            for &cand in FALLBACK_SANS_CANDIDATES {
                if let Some(m) = query_family_metrics(
                    sys_db,
                    cand,
                    fontdb::Weight::NORMAL,
                    fontdb::Style::Normal,
                ) {
                    return Some(m);
                }
            }
            None
        })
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
            let sys_db = system_font_db();
            for &cand in FALLBACK_MATH_CANDIDATES {
                if let Some(m) = query_family_metrics(
                    sys_db,
                    cand,
                    fontdb::Weight::NORMAL,
                    fontdb::Style::Normal,
                ) {
                    return Some(m);
                }
            }
            None
        })
        .clone()
}

fn fallback_cjk_faces() -> &'static [Arc<CachedFontMetrics>] {
    FALLBACK_CJK_FACES.get_or_init(|| {
        let sys_db = system_font_db();
        let mut faces = Vec::new();
        for &cand in FALLBACK_CJK_CANDIDATES {
            if let Some(m) =
                query_family_metrics(sys_db, cand, fontdb::Weight::NORMAL, fontdb::Style::Normal)
            {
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
///
/// Resolution order:
/// 1. Runtime-registered user fonts (`registered_font_paths` / `registered_font_bytes`).
/// 2. For default sans-serif (`""`, `"TeX Gyre Heros"`, `"sans-serif"`, `"Helvetica"`, `"Arial"`),
///    loads directly from `FAST_FONT_GROUPS` without walking `/usr/share/fonts`.
/// 3. For non-default comma-separated families, resolves each token strictly in order across
///    `user_db -> fast_db -> lazy system_font_db()`.
pub fn resolve_font_metrics(
    font_family: &str,
    bold: bool,
    italic: bool,
) -> Option<Arc<CachedFontMetrics>> {
    let generation = crate::font_registry_generation();
    let trimmed = font_family.trim();
    let first_tok = trimmed
        .split(',')
        .next()
        .unwrap_or("")
        .trim()
        .trim_matches(|c| c == '\'' || c == '"');
    let use_fast_default = is_default_sans_stack(trimmed);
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
        // Match `plotato-render-wgpu` / `plotato-export-pdf` priority:
        // 1. Exact requested family token in `user_db`, then `fast_db`.
        // 2. `SANS_CANDIDATES` in strict priority order checking `user_db` before `fast_db`.
        // 3. Any face in `user_db`, then `fast_db`, then `system_font_db()`.
        let mut found = None;
        if !first_tok.is_empty() && !first_tok.eq_ignore_ascii_case("sans-serif") {
            if let Some(udb) = user_db {
                found = query_family_metrics(udb, first_tok, weight, style);
            }
            if found.is_none() && !fast_db.is_empty() {
                found = query_family_metrics(fast_db, first_tok, weight, style);
            }
        }
        if found.is_none() {
            for &cand in SANS_CANDIDATES {
                if let Some(udb) = user_db
                    && let Some(m) = query_family_metrics(udb, cand, weight, style)
                {
                    found = Some(m);
                    break;
                }
                if !fast_db.is_empty()
                    && let Some(m) = query_family_metrics(fast_db, cand, weight, style)
                {
                    found = Some(m);
                    break;
                }
            }
        }
        if found.is_none()
            && let Some(udb) = user_db
        {
            found = load_best_sans_metrics(udb, weight, style);
        }
        if found.is_none() && !fast_db.is_empty() {
            found = load_best_sans_metrics(fast_db, weight, style);
        }
        if found.is_none() {
            found = load_best_sans_metrics(system_font_db(), weight, style);
        }
        found
    } else {
        // Non-default family: resolve comma-separated tokens strictly in order across
        // user_db -> fast_db -> lazy system_font_db().
        let mut full_sys_db: Option<&'static fontdb::Database> = None;
        let mut found = None;
        for raw in trimmed.split(',') {
            let tok = raw.trim().trim_matches(|c| c == '\'' || c == '"');
            if tok.is_empty() {
                continue;
            }
            if let Some(udb) = user_db
                && let Some(m) = load_single_token_in_db(udb, tok, weight, style)
            {
                found = Some(m);
                break;
            }
            if !fast_db.is_empty()
                && let Some(m) = load_single_token_in_db(fast_db, tok, weight, style)
            {
                found = Some(m);
                break;
            }
            let sys_db = *full_sys_db.get_or_insert_with(system_font_db);
            if let Some(m) = load_single_token_in_db(sys_db, tok, weight, style) {
                found = Some(m);
                break;
            }
        }
        if found.is_none() {
            if !fast_db.is_empty() {
                found = load_best_sans_metrics(fast_db, weight, style);
            }
            if found.is_none() {
                found = load_best_sans_metrics(system_font_db(), weight, style);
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
///
/// Falls back to the embedded `TeX Gyre Heros` OpenType table ONLY when zero usable fonts exist
/// on the host (e.g. fontless container).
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

#[cfg(test)]
mod cjk_tests {
    use super::*;

    #[test]
    fn cjk_wide_character_detection_and_measurement() {
        assert!(crate::contains_cjk("温度分布 (℃)"));
        assert!(crate::contains_cjk("東京データ"));
        assert!(crate::contains_cjk("서울 그래프"));
        assert!(!crate::contains_cjk("Temperature (K)"));

        let fs = 10.0;
        let (w_cjk, h_cjk) = crate::estimate_text_size("温度分布", fs, false);
        assert!(
            w_cjk >= 3.5 * fs && w_cjk <= 4.5 * fs,
            "expected 4 CJK ideographs to measure ~4.0 em wide, got {w_cjk:.2}pt"
        );
        assert!(h_cjk >= fs);

        let w_real = measure_plain_run_width_real("温度分布", fs, false, false, "")
            .expect("real CJK width measurement");
        assert!(
            w_real >= 3.0 * fs && w_real <= 5.0 * fs,
            "expected real CJK width for 4 ideographs in [30, 50]pt, got {w_real:.2}pt"
        );

        let w_mixed =
            measure_plain_run_width_real("Time 時間 ($t$)", fs, false, false, "").unwrap();
        let w_ascii = measure_plain_run_width_real("Time  ($t$)", fs, false, false, "").unwrap();
        assert!(
            w_mixed > w_ascii + 1.4 * fs,
            "mixed CJK+Latin width ({w_mixed:.2}) should exceed ASCII-only ({w_ascii:.2}) by ~2 em"
        );
    }
}
