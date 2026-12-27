//! Crisp TrueType text rasterizer using `fontdb` and `fontdue`.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use fontdue::{Font, FontSettings, Metrics};
use plotato_core::TextMode;
use plotato_style::{
    Color, DEFAULT_LINESPACING, FontWeight, MathFontStyle, MathPrimitive, MathRun, MathRunStyle,
    TextAlign, has_rich_mathtext, is_combining_mark, layout_mathtext_with_linespacing_styled,
    parse_mathtext_lines, parse_plain_text_lines,
};

use crate::WgpuError;

thread_local! {
    static ACTIVE_WGPU_TEXT_MODE: Cell<TextMode> = const { Cell::new(TextMode::MathText) };
}

pub(crate) struct ActiveWgpuTextModeGuard {
    prev: TextMode,
}

impl ActiveWgpuTextModeGuard {
    pub(crate) fn set(mode: TextMode) -> Self {
        let prev = ACTIVE_WGPU_TEXT_MODE.with(|cell| cell.replace(mode));
        Self { prev }
    }
}

impl Drop for ActiveWgpuTextModeGuard {
    fn drop(&mut self) {
        ACTIVE_WGPU_TEXT_MODE.with(|cell| cell.set(self.prev));
    }
}

#[inline]
pub(crate) fn active_wgpu_text_mode() -> TextMode {
    ACTIVE_WGPU_TEXT_MODE.with(Cell::get)
}

#[inline]
fn wgpu_parse_lines(text: &str) -> Vec<Vec<MathRun>> {
    if active_wgpu_text_mode() == TextMode::Plain {
        parse_plain_text_lines(text)
    } else {
        parse_mathtext_lines(text)
    }
}

#[inline]
fn wgpu_has_rich_mathtext(text: &str) -> bool {
    active_wgpu_text_mode() == TextMode::MathText && has_rich_mathtext(text)
}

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

const FALLBACK_CANDIDATES: &[&str] = &["DejaVu Sans", "Noto Sans", "FreeSans", "Liberation Sans"];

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

#[derive(Debug, Clone, Copy)]
pub struct TextBbox {
    pub facecolor: Color,
    pub edgecolor: Color,
    pub linewidth_pt: f64,
    pub pad_x_pt: f64,
    pub pad_y_pt: f64,
    pub radius_pt: f64,
}

#[derive(Debug, Clone)]
pub struct TextLabel {
    pub text: String,
    pub x_pt: f64,
    pub y_pt: f64,
    pub font_size_pt: f64,
    pub weight: FontWeight,
    pub italic: bool,
    pub color: Color,
    pub align: TextAlign,
    pub rotation_deg: f64,
    pub border_color: Option<Color>,
    pub border_width_pt: f64,
    pub bbox: Option<TextBbox>,
    pub linespacing: Option<f64>,
}

/// Measure formatted text width and height in typographic points (`pt`).
#[allow(dead_code)]
pub(crate) fn measure_text_box_pt_with_linespacing(
    text: &str,
    font_size_pt: f64,
    weight: FontWeight,
    linespacing: f64,
    font_family: &str,
) -> (f64, f64) {
    measure_text_box_pt_styled(text, font_size_pt, weight, false, linespacing, font_family)
}

pub(crate) fn measure_text_box_pt_styled(
    text: &str,
    font_size_pt: f64,
    weight: FontWeight,
    italic: bool,
    linespacing: f64,
    font_family: &str,
) -> (f64, f64) {
    let lines = wgpu_parse_lines(text);
    if lines.is_empty() || !font_size_pt.is_finite() || font_size_pt <= 0.0 {
        return (0.0, 0.0);
    }
    let ls = if linespacing.is_finite() && linespacing > 0.0 {
        linespacing
    } else {
        DEFAULT_LINESPACING
    };
    let mode = active_wgpu_text_mode();
    if mode == TextMode::Typst {
        return plotato_style::measure_typst_text_size_for_family_styled(
            text,
            font_size_pt,
            matches!(weight, FontWeight::Bold),
            italic,
            ls,
            font_family,
        );
    }
    if wgpu_has_rich_mathtext(text) {
        let layout = layout_mathtext_with_linespacing_styled(
            text,
            font_size_pt,
            matches!(weight, FontWeight::Bold),
            italic,
            ls,
            font_family,
        );
        return (layout.width_pt, layout.height_pt);
    }
    let Some(fonts) = load_fonts_for_family(font_family) else {
        return plotato_style::measure_text_size_for_mode_styled(
            text,
            font_size_pt,
            matches!(weight, FontWeight::Bold),
            italic,
            ls,
            font_family,
            mode.into(),
        );
    };
    let px_size = font_size_pt.clamp(1.0, 512.0) as f32;
    let n_lines = lines.len().max(1);
    let mut max_w = 0.0_f64;
    for line in &lines {
        if !line.is_empty() {
            max_w = max_w.max(measure_runs_width_px_styled(
                fonts.as_ref(),
                weight,
                italic,
                line,
                px_size,
            ) as f64);
        }
    }
    let h = font_size_pt * ls * (n_lines as f64);
    (max_w, h)
}

pub(crate) struct FontPack {
    regular: Font,
    bold: Font,
    family_spec: String,
    italic: OnceLock<Option<Font>>,
    bold_italic: OnceLock<Option<Font>>,
    mono: OnceLock<Option<Font>>,
    fallback: OnceLock<Option<Font>>,
    fallback_italic: OnceLock<Option<Font>>,
    fallback_math: OnceLock<Option<Font>>,
    fallback_cjk: OnceLock<Vec<Font>>,
    fallback_user_db: Option<Arc<fontdb::Database>>,
}

impl FontPack {
    fn new(
        regular: Font,
        bold: Font,
        family_spec: String,
        fallback_user_db: Option<Arc<fontdb::Database>>,
    ) -> Self {
        Self {
            regular,
            bold,
            family_spec,
            italic: OnceLock::new(),
            bold_italic: OnceLock::new(),
            mono: OnceLock::new(),
            fallback: OnceLock::new(),
            fallback_italic: OnceLock::new(),
            fallback_math: OnceLock::new(),
            fallback_cjk: OnceLock::new(),
            fallback_user_db,
        }
    }

    fn load_styled_font(&self, weight: fontdb::Weight, style: fontdb::Style) -> Option<Font> {
        let try_in = |db: &fontdb::Database, fam: &str| -> Option<Font> {
            for st in [style, fontdb::Style::Oblique] {
                let q = fontdb::Query {
                    families: &[fontdb::Family::Name(fam)],
                    weight,
                    stretch: fontdb::Stretch::Normal,
                    style: st,
                };
                if let Some(id) = db.query(&q)
                    && let Some(f) = try_load_font(db, id)
                {
                    return Some(f);
                }
                if style == fontdb::Style::Normal {
                    break;
                }
            }
            None
        };
        let fast_db = fast_system_font_db();
        if !self.family_spec.is_empty() {
            for raw in self.family_spec.split(',') {
                let tok = raw.trim().trim_matches(|c| c == '\'' || c == '"');
                if tok.is_empty() {
                    continue;
                }
                if let Some(udb) = &self.fallback_user_db
                    && let Some(f) = try_in(udb, tok)
                {
                    return Some(f);
                }
                if !fast_db.is_empty()
                    && let Some(f) = try_in(fast_db, tok)
                {
                    return Some(f);
                }
                if let Some(f) = try_in(system_font_db(), tok) {
                    return Some(f);
                }
            }
        }
        for &cand in SANS_CANDIDATES {
            if !fast_db.is_empty()
                && let Some(f) = try_in(fast_db, cand)
            {
                return Some(f);
            }
            if let Some(f) = try_in(system_font_db(), cand) {
                return Some(f);
            }
        }
        None
    }

    fn select_math_style(&self, style: MathFontStyle) -> (u8, &Font) {
        match style {
            MathFontStyle::Normal | MathFontStyle::Sans => (0, &self.regular),
            MathFontStyle::Bold => (1, &self.bold),
            MathFontStyle::Italic => {
                if let Some(f) = self
                    .italic
                    .get_or_init(|| {
                        self.load_styled_font(fontdb::Weight::NORMAL, fontdb::Style::Italic)
                    })
                    .as_ref()
                {
                    (3, f)
                } else {
                    (0, &self.regular)
                }
            }
            MathFontStyle::BoldItalic => {
                if let Some(f) = self
                    .bold_italic
                    .get_or_init(|| {
                        self.load_styled_font(fontdb::Weight::BOLD, fontdb::Style::Italic)
                    })
                    .as_ref()
                {
                    (4, f)
                } else {
                    (1, &self.bold)
                }
            }
            MathFontStyle::Mono => {
                if let Some(f) = self
                    .mono
                    .get_or_init(|| {
                        let sys_db = system_font_db();
                        for &cand in MONO_CANDIDATES {
                            if let Some(font) =
                                query_family_font(sys_db, cand, fontdb::Weight::NORMAL)
                            {
                                return Some(font);
                            }
                        }
                        None
                    })
                    .as_ref()
                {
                    (5, f)
                } else {
                    (0, &self.regular)
                }
            }
        }
    }

    fn fallback_font(&self) -> Option<&Font> {
        self.fallback
            .get_or_init(|| {
                if let Some(udb) = &self.fallback_user_db
                    && let Some(f) = load_fallback_font(udb)
                {
                    return Some(f);
                }
                let fast_db = fast_system_font_db();
                if !fast_db.is_empty()
                    && let Some(f) = load_fallback_font(fast_db)
                {
                    return Some(f);
                }
                load_fallback_font(system_font_db())
            })
            .as_ref()
    }

    fn fallback_math_font(&self) -> Option<&Font> {
        self.fallback_math
            .get_or_init(|| {
                for &path_str in plotato_style::font_metrics::FAST_MATH_FONT_PATHS {
                    let path = std::path::Path::new(path_str);
                    if path.is_file()
                        && let Ok(bytes) = std::fs::read(path)
                    {
                        let settings = FontSettings {
                            collection_index: 0,
                            scale: 40.0,
                            load_substitutions: true,
                        };
                        if let Ok(font) = Font::from_bytes(bytes, settings) {
                            return Some(font);
                        }
                    }
                }
                let sys_db = system_font_db();
                for &cand in FALLBACK_MATH_CANDIDATES {
                    if let Some(font) = query_family_font(sys_db, cand, fontdb::Weight::NORMAL) {
                        return Some(font);
                    }
                }
                None
            })
            .as_ref()
    }

    #[allow(dead_code)]
    fn font_for_char(&self, weight: FontWeight, ch: char) -> (u8, &Font) {
        let style = if matches!(weight, FontWeight::Bold) {
            MathFontStyle::Bold
        } else {
            MathFontStyle::Normal
        };
        self.font_for_char_styled(style, ch)
    }

    fn fallback_italic_font(&self) -> Option<&Font> {
        self.fallback_italic
            .get_or_init(|| {
                let try_in = |db: &fontdb::Database| -> Option<Font> {
                    for &cand in FALLBACK_CANDIDATES {
                        for st in [fontdb::Style::Italic, fontdb::Style::Oblique] {
                            let q = fontdb::Query {
                                families: &[fontdb::Family::Name(cand)],
                                weight: fontdb::Weight::NORMAL,
                                stretch: fontdb::Stretch::Normal,
                                style: st,
                            };
                            if let Some(id) = db.query(&q)
                                && let Some(f) = try_load_font(db, id)
                            {
                                return Some(f);
                            }
                        }
                    }
                    None
                };
                let fast_db = fast_system_font_db();
                if !fast_db.is_empty()
                    && let Some(f) = try_in(fast_db)
                {
                    return Some(f);
                }
                try_in(system_font_db())
            })
            .as_ref()
    }

    fn fallback_cjk_fonts(&self) -> &[Font] {
        fn push_family(
            out: &mut Vec<Font>,
            seen_families: &mut Vec<String>,
            db: &fontdb::Database,
            fam: &str,
        ) {
            if out.len() >= 16 || seen_families.iter().any(|s| s.eq_ignore_ascii_case(fam)) {
                return;
            }
            if let Some(f) = query_family_font(db, fam, fontdb::Weight::NORMAL) {
                seen_families.push(fam.to_string());
                out.push(f);
            }
        }
        self.fallback_cjk.get_or_init(|| {
            let mut out = Vec::new();
            let mut seen_families: Vec<String> = Vec::new();
            if let Some(udb) = &self.fallback_user_db {
                for face in udb.faces() {
                    if let Some((fam, _)) = face.families.first() {
                        push_family(&mut out, &mut seen_families, udb, fam);
                    }
                }
            }
            let sys_db = system_font_db();
            for &cand in plotato_style::font_metrics::FALLBACK_CJK_CANDIDATES {
                push_family(&mut out, &mut seen_families, sys_db, cand);
            }
            for face in sys_db.faces() {
                if out.len() >= 16 {
                    break;
                }
                if face.style != fontdb::Style::Normal || face.weight != fontdb::Weight::NORMAL {
                    continue;
                }
                let Some((fam, _)) = face.families.first() else {
                    continue;
                };
                let low = fam.to_ascii_lowercase();
                let looks_cjk = low.contains("cjk")
                    || low.contains("han")
                    || low.contains("jp")
                    || low.contains("kr")
                    || low.contains("nanum")
                    || low.contains("gothic")
                    || low.contains("mincho")
                    || low.contains("meiryo")
                    || low.contains("pingfang")
                    || low.contains("hiragino")
                    || low.contains("malgun")
                    || low.contains("yahei")
                    || low.contains("simsun")
                    || low.contains("simhei")
                    || low.contains("wenquanyi")
                    || low.contains("m+ ")
                    || low.starts_with("ipa")
                    || low.contains("takao")
                    || low.contains("uming")
                    || low.contains("ukai");
                if looks_cjk {
                    push_family(&mut out, &mut seen_families, sys_db, fam);
                }
            }
            out
        })
    }

    fn font_for_char_styled(&self, style: MathFontStyle, ch: char) -> (u8, &Font) {
        let (slot, primary) = self.select_math_style(style);
        if primary.lookup_glyph_index(ch) != 0 {
            return (slot, primary);
        }
        if style.is_italic()
            && let Some(fbi) = self.fallback_italic_font()
            && fbi.lookup_glyph_index(ch) != 0
        {
            return (7, fbi);
        }
        if let Some(fb) = self.fallback_font()
            && fb.lookup_glyph_index(ch) != 0
        {
            return (2, fb);
        }
        if let Some(fbm) = self.fallback_math_font()
            && fbm.lookup_glyph_index(ch) != 0
        {
            return (6, fbm);
        }
        if !ch.is_ascii() {
            for (idx, fb) in self.fallback_cjk_fonts().iter().enumerate() {
                if fb.lookup_glyph_index(ch) != 0 {
                    return (8u8.saturating_add(idx as u8), fb);
                }
            }
        }
        (slot, primary)
    }
}

type CustomFontPackCache = RwLock<Option<(u64, Option<Arc<FontPack>>)>>;
type FamilyFontPackCache = RwLock<HashMap<(u64, String), Option<Arc<FontPack>>>>;
type RegisteredFontDbCache = RwLock<Option<(u64, Arc<fontdb::Database>)>>;

static FAST_SYS_FONT_DB: OnceLock<fontdb::Database> = OnceLock::new();
static SYSTEM_FONT_DB: OnceLock<fontdb::Database> = OnceLock::new();
static DEFAULT_FONT_PACK: OnceLock<Option<Arc<FontPack>>> = OnceLock::new();
static CUSTOM_FONT_PACK: OnceLock<CustomFontPackCache> = OnceLock::new();
static FAMILY_FONT_PACK: OnceLock<FamilyFontPackCache> = OnceLock::new();
static REGISTERED_FONT_DB: OnceLock<RegisteredFontDbCache> = OnceLock::new();

fn fast_system_font_db() -> &'static fontdb::Database {
    FAST_SYS_FONT_DB.get_or_init(|| {
        let mut db = fontdb::Database::new();
        let mut loaded_groups = 0usize;
        for group in crate::cpu::FAST_FONT_GROUPS {
            let mut group_loaded = false;
            for &path_str in *group {
                let path = std::path::Path::new(path_str);
                if path.is_file() && db.load_font_file(path).is_ok() {
                    group_loaded = true;
                }
            }
            if group_loaded {
                loaded_groups += 1;
                if loaded_groups >= 2 {
                    break;
                }
            }
        }
        db
    })
}

fn system_font_db() -> &'static fontdb::Database {
    SYSTEM_FONT_DB.get_or_init(|| {
        let mut db = fontdb::Database::new();
        db.load_system_fonts();
        db
    })
}

fn registered_font_db(generation: u64) -> Arc<fontdb::Database> {
    let lock = REGISTERED_FONT_DB.get_or_init(|| RwLock::new(None));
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
    for path in plotato_style::registered_font_paths() {
        let _ = db.load_font_file(&path);
    }
    for (_name, bytes) in plotato_style::registered_font_bytes() {
        db.load_font_source(fontdb::Source::Binary(bytes));
    }
    let db = Arc::new(db);
    *guard = Some((generation, Arc::clone(&db)));
    db
}

fn default_font_pack() -> Option<Arc<FontPack>> {
    DEFAULT_FONT_PACK
        .get_or_init(|| {
            let fast_db = fast_system_font_db();
            let db = if !fast_db.is_empty() {
                fast_db
            } else {
                system_font_db()
            };
            let regular = load_best_font(db, fontdb::Weight::NORMAL)?;
            let bold = load_best_font(db, fontdb::Weight::BOLD).unwrap_or_else(|| regular.clone());
            Some(Arc::new(FontPack::new(regular, bold, String::new(), None)))
        })
        .clone()
}

fn load_best_font_with_user_priority(
    user_db: &fontdb::Database,
    sys_db: &fontdb::Database,
    weight: fontdb::Weight,
) -> Option<Font> {
    for &family in SANS_CANDIDATES {
        if let Some(font) = query_family_font(user_db, family, weight) {
            return Some(font);
        }
        let query = fontdb::Query {
            families: &[fontdb::Family::Name(family)],
            weight,
            stretch: fontdb::Stretch::Normal,
            style: fontdb::Style::Normal,
        };
        if let Some(id) = sys_db.query(&query)
            && let Some(font) = try_load_font(sys_db, id)
        {
            return Some(font);
        }
    }

    if let Some(font) = load_best_font(user_db, weight) {
        return Some(font);
    }
    load_best_font(sys_db, weight)
}

fn load_fonts() -> Option<Arc<FontPack>> {
    let generation = plotato_style::font_registry_generation();
    if generation == 0 {
        return default_font_pack();
    }

    let lock = CUSTOM_FONT_PACK.get_or_init(|| RwLock::new(None));
    if let Some((cached_gen, cached_pack)) = lock.read().unwrap_or_else(|e| e.into_inner()).as_ref()
        && *cached_gen == generation
    {
        return cached_pack.clone();
    }

    let mut guard = lock.write().unwrap_or_else(|e| e.into_inner());
    if let Some((cached_gen, cached_pack)) = guard.as_ref()
        && *cached_gen == generation
    {
        return cached_pack.clone();
    }

    let user_db = registered_font_db(generation);
    let built = if user_db.is_empty() {
        default_font_pack()
    } else {
        let sys_db = system_font_db();
        let regular = load_best_font_with_user_priority(&user_db, sys_db, fontdb::Weight::NORMAL)?;
        let bold = load_best_font_with_user_priority(&user_db, sys_db, fontdb::Weight::BOLD)
            .unwrap_or_else(|| regular.clone());
        Some(Arc::new(FontPack::new(
            regular,
            bold,
            String::new(),
            Some(user_db),
        )))
    };

    *guard = Some((generation, built.clone()));
    built
}

fn load_font_for_single_token_in_db(
    db: &fontdb::Database,
    tok: &str,
    weight: fontdb::Weight,
) -> Option<Font> {
    let query_generic = |generic: fontdb::Family<'_>, candidates: &[&str]| -> Option<Font> {
        for &cand in candidates {
            if let Some(f) = query_family_font(db, cand, weight) {
                return Some(f);
            }
        }
        let q = fontdb::Query {
            families: &[generic],
            weight,
            stretch: fontdb::Stretch::Normal,
            style: fontdb::Style::Normal,
        };
        db.query(&q).and_then(|id| try_load_font(db, id))
    };

    match tok.to_ascii_lowercase().as_str() {
        "serif" => query_generic(fontdb::Family::Serif, SERIF_CANDIDATES),
        "sans-serif" | "sans" | "sans serif" => {
            query_generic(fontdb::Family::SansSerif, SANS_CANDIDATES)
        }
        "monospace" | "mono" => query_generic(fontdb::Family::Monospace, MONO_CANDIDATES),
        _ => query_family_font(db, tok, weight),
    }
}

/// Resolve a CSS-style comma-separated `family_spec` strictly in requested token order.
///
/// For each token, checks `user_db`, then `fast_db`, then lazily `system_font_db()` before
/// ever advancing to the next fallback token. This guarantees e.g. `"DejaVu Serif, sans-serif"`
/// resolves an installed Serif font from `system_font_db()` rather than matching the trailing
/// `"sans-serif"` inside `fast_db`.
fn load_font_for_family_spec_ordered(
    user_db: Option<&fontdb::Database>,
    fast_db: &fontdb::Database,
    family_spec: &str,
    weight: fontdb::Weight,
) -> Option<Font> {
    let mut full_sys_db: Option<&'static fontdb::Database> = None;

    for raw in family_spec.split(',') {
        let tok = raw.trim().trim_matches(|c| c == '\'' || c == '"');
        if tok.is_empty() {
            continue;
        }
        if let Some(udb) = user_db
            && let Some(f) = load_font_for_single_token_in_db(udb, tok, weight)
        {
            return Some(f);
        }
        if !fast_db.is_empty()
            && let Some(f) = load_font_for_single_token_in_db(fast_db, tok, weight)
        {
            return Some(f);
        }
        let sys_db = *full_sys_db.get_or_insert_with(system_font_db);
        if let Some(f) = load_font_for_single_token_in_db(sys_db, tok, weight) {
            return Some(f);
        }
    }
    None
}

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
        let is_primary_default = tok.eq_ignore_ascii_case("TeX Gyre Heros")
            || tok.eq_ignore_ascii_case("sans-serif")
            || tok.eq_ignore_ascii_case("Helvetica")
            || tok.eq_ignore_ascii_case("Arial");
        if idx == 0 {
            if !is_primary_default {
                return false;
            }
        } else if !is_primary_default && !tok.eq_ignore_ascii_case("DejaVu Sans") {
            return false;
        }
    }
    saw_any || trimmed.is_empty()
}

fn load_fonts_for_family(family_spec: &str) -> Option<Arc<FontPack>> {
    let trimmed = family_spec.trim();
    if is_default_sans_stack(trimmed) {
        return load_fonts();
    }

    let generation = plotato_style::font_registry_generation();
    let key = (generation, trimmed.to_string());
    let lock = FAMILY_FONT_PACK.get_or_init(|| RwLock::new(HashMap::new()));
    if let Some(cached) = lock
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .cloned()
    {
        return cached;
    }

    let user_db_arc = if generation > 0 {
        Some(registered_font_db(generation))
    } else {
        None
    };
    let user_db = user_db_arc.as_deref().filter(|db| !db.is_empty());

    let fast_db = fast_system_font_db();
    let built = if let Some(regular) =
        load_font_for_family_spec_ordered(user_db, fast_db, trimmed, fontdb::Weight::NORMAL)
    {
        let bold =
            load_font_for_family_spec_ordered(user_db, fast_db, trimmed, fontdb::Weight::BOLD)
                .unwrap_or_else(|| regular.clone());
        Some(Arc::new(FontPack::new(
            regular,
            bold,
            trimmed.to_string(),
            user_db_arc.filter(|db| !db.is_empty()),
        )))
    } else {
        load_fonts()
    };

    lock.write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, built.clone());
    built
}

fn query_family_font(db: &fontdb::Database, family: &str, weight: fontdb::Weight) -> Option<Font> {
    let query = fontdb::Query {
        families: &[fontdb::Family::Name(family)],
        weight,
        stretch: fontdb::Stretch::Normal,
        style: fontdb::Style::Normal,
    };
    if let Some(id) = db.query(&query)
        && let Some(font) = try_load_font(db, id)
    {
        return Some(font);
    }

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
        if face.style == fontdb::Style::Normal
            && face.weight == weight
            && let Some(font) = try_load_font(db, face.id)
        {
            return Some(font);
        }
        if fallback_normal.is_none() && face.style == fontdb::Style::Normal {
            fallback_normal = Some(face.id);
        }
        if fallback_any.is_none() {
            fallback_any = Some(face.id);
        }
    }
    if let Some(id) = fallback_normal
        && let Some(font) = try_load_font(db, id)
    {
        return Some(font);
    }
    if let Some(id) = fallback_any
        && let Some(font) = try_load_font(db, id)
    {
        return Some(font);
    }
    None
}

fn load_fallback_font(db: &fontdb::Database) -> Option<Font> {
    for &family in FALLBACK_CANDIDATES {
        let query = fontdb::Query {
            families: &[fontdb::Family::Name(family)],
            weight: fontdb::Weight::NORMAL,
            stretch: fontdb::Stretch::Normal,
            style: fontdb::Style::Normal,
        };
        if let Some(id) = db.query(&query)
            && let Some(font) = try_load_font(db, id)
        {
            return Some(font);
        }
    }
    None
}

fn try_load_font(db: &fontdb::Database, id: fontdb::ID) -> Option<Font> {
    db.with_face_data(id, |bytes, index| {
        let settings = FontSettings {
            collection_index: index,
            scale: 40.0,
            load_substitutions: true,
        };
        Font::from_bytes(bytes, settings).ok()
    })
    .flatten()
}

fn load_best_font(db: &fontdb::Database, weight: fontdb::Weight) -> Option<Font> {
    for &family in SANS_CANDIDATES {
        let query = fontdb::Query {
            families: &[fontdb::Family::Name(family)],
            weight,
            stretch: fontdb::Stretch::Normal,
            style: fontdb::Style::Normal,
        };
        if let Some(id) = db.query(&query)
            && let Some(font) = try_load_font(db, id)
        {
            return Some(font);
        }
    }

    let generic_sans = fontdb::Query {
        families: &[fontdb::Family::SansSerif],
        weight,
        stretch: fontdb::Stretch::Normal,
        style: fontdb::Style::Normal,
    };
    if let Some(id) = db.query(&generic_sans)
        && let Some(font) = try_load_font(db, id)
    {
        return Some(font);
    }

    let mut fallback: Option<fontdb::ID> = None;
    for face in db.faces() {
        if face.style == fontdb::Style::Normal
            && face.weight == weight
            && let Some(font) = try_load_font(db, face.id)
        {
            return Some(font);
        }
        if fallback.is_none() && face.style == fontdb::Style::Normal {
            fallback = Some(face.id);
        }
    }
    if let Some(id) = fallback
        && let Some(font) = try_load_font(db, id)
    {
        return Some(font);
    }
    for face in db.faces() {
        if let Some(font) = try_load_font(db, face.id) {
            return Some(font);
        }
    }
    None
}

type GlyphKey = (u8, char, u32);
type GlyphEntry = (Metrics, Vec<u8>);

const MAX_GLYPH_CACHE_ENTRIES: usize = 4096;
static GLOBAL_GLYPH_CACHE: OnceLock<Mutex<((u64, String), HashMap<GlyphKey, GlyphEntry>)>> =
    OnceLock::new();

fn global_glyph_cache() -> &'static Mutex<((u64, String), HashMap<GlyphKey, GlyphEntry>)> {
    GLOBAL_GLYPH_CACHE.get_or_init(|| Mutex::new(((0, String::new()), HashMap::with_capacity(512))))
}

struct PlacedGlyph {
    lx: i32,
    ly: i32,
    width: usize,
    height: usize,
    key: GlyphKey,
}

#[derive(Clone, Copy)]
struct BlendTarget<'a> {
    premul: bool,
    clip_mask: Option<&'a [u8]>,
}

/// Composite all positioned TrueType labels onto an RGBA8 pixel buffer.
#[allow(dead_code)]
pub fn composite_labels(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    labels: &[TextLabel],
    dpi: f64,
) -> Result<(), WgpuError> {
    composite_labels_with_order(
        pixels,
        width,
        height,
        labels,
        dpi,
        false,
        "",
        BlendTarget {
            premul: false,
            clip_mask: None,
        },
    )
}

/// Composite all positioned TrueType labels onto an RGBA8 pixel buffer using `font_family`.
#[cfg(feature = "wgpu")]
pub fn composite_labels_with_family(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    labels: &[TextLabel],
    dpi: f64,
    font_family: &str,
) -> Result<(), WgpuError> {
    composite_labels_with_order(
        pixels,
        width,
        height,
        labels,
        dpi,
        false,
        font_family,
        BlendTarget {
            premul: false,
            clip_mask: None,
        },
    )
}

/// Composite all positioned TrueType labels onto a premultiplied RGBA8 `tiny_skia::Pixmap` buffer,
/// optionally clipped by a `width * height` alpha mask (`tiny_skia::Mask::data()`).
pub(crate) fn composite_labels_premul_with_family(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    labels: &[TextLabel],
    dpi: f64,
    font_family: &str,
    clip_mask: Option<&[u8]>,
) -> Result<(), WgpuError> {
    composite_labels_with_order(
        pixels,
        width,
        height,
        labels,
        dpi,
        false,
        font_family,
        BlendTarget {
            premul: true,
            clip_mask,
        },
    )
}

/// Composite all positioned TrueType labels onto a BGRA8 pixel buffer (zero-swap GPUI fast path).
#[allow(dead_code)]
pub fn composite_labels_bgra(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    labels: &[TextLabel],
    dpi: f64,
) -> Result<(), WgpuError> {
    composite_labels_with_order(
        pixels,
        width,
        height,
        labels,
        dpi,
        true,
        "",
        BlendTarget {
            premul: false,
            clip_mask: None,
        },
    )
}

/// Composite all positioned TrueType labels onto a BGRA8 pixel buffer using `font_family`.
#[cfg(feature = "wgpu")]
pub fn composite_labels_bgra_with_family(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    labels: &[TextLabel],
    dpi: f64,
    font_family: &str,
) -> Result<(), WgpuError> {
    composite_labels_with_order(
        pixels,
        width,
        height,
        labels,
        dpi,
        true,
        font_family,
        BlendTarget {
            premul: false,
            clip_mask: None,
        },
    )
}

/// Composite positioned TrueType labels from an iterator onto an RGBA8 pixel buffer using `font_family`.
#[cfg(feature = "wgpu")]
pub(crate) fn composite_labels_iter_with_family<'a, I>(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    labels: I,
    dpi: f64,
    font_family: &str,
) -> Result<(), WgpuError>
where
    I: IntoIterator<Item = &'a TextLabel>,
{
    composite_labels_with_order_iter(
        pixels,
        width,
        height,
        labels,
        dpi,
        false,
        font_family,
        BlendTarget {
            premul: false,
            clip_mask: None,
        },
    )
}

/// Composite positioned TrueType labels from an iterator onto a BGRA8 pixel buffer using `font_family`.
#[cfg(feature = "wgpu")]
pub(crate) fn composite_labels_bgra_iter_with_family<'a, I>(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    labels: I,
    dpi: f64,
    font_family: &str,
) -> Result<(), WgpuError>
where
    I: IntoIterator<Item = &'a TextLabel>,
{
    composite_labels_with_order_iter(
        pixels,
        width,
        height,
        labels,
        dpi,
        true,
        font_family,
        BlendTarget {
            premul: false,
            clip_mask: None,
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn composite_labels_with_order(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    labels: &[TextLabel],
    dpi: f64,
    bgra: bool,
    font_family: &str,
    target: BlendTarget<'_>,
) -> Result<(), WgpuError> {
    composite_labels_with_order_iter(
        pixels,
        width,
        height,
        labels.iter(),
        dpi,
        bgra,
        font_family,
        target,
    )
}

#[allow(clippy::too_many_arguments)]
fn composite_labels_with_order_iter<'a, I>(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    labels: I,
    dpi: f64,
    bgra: bool,
    font_family: &str,
    target: BlendTarget<'_>,
) -> Result<(), WgpuError>
where
    I: IntoIterator<Item = &'a TextLabel>,
{
    let mut labels = labels.into_iter().peekable();
    if labels.peek().is_none() || width == 0 || height == 0 || !dpi.is_finite() || dpi <= 0.0 {
        return Ok(());
    }
    let font_gen = plotato_style::font_registry_generation();
    let Some(fonts) = load_fonts_for_family(font_family) else {
        // Graceful fallback in completely fontless environments: preserve rendered graphics without panicking.
        return Ok(());
    };
    let scale = (dpi / 72.0) as f32;
    let max_coord_x = (width as f32) * 2.0 + 4096.0;
    let max_coord_y = (height as f32) * 2.0 + 4096.0;
    let mut glyph_cache_guard = global_glyph_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let cache_tag = (font_gen, font_family.trim().to_string());
    if glyph_cache_guard.0 != cache_tag || glyph_cache_guard.1.len() > MAX_GLYPH_CACHE_ENTRIES {
        glyph_cache_guard.1.clear();
        glyph_cache_guard.0 = cache_tag;
    }
    let glyph_cache = &mut glyph_cache_guard.1;

    for label in labels {
        if label.text.is_empty()
            || !label.x_pt.is_finite()
            || !label.y_pt.is_finite()
            || !label.font_size_pt.is_finite()
            || label.font_size_pt <= 0.0
            || !label.color.a.is_finite()
            || label.color.a <= 0.0
        {
            continue;
        }

        let lines = wgpu_parse_lines(&label.text);
        if lines.is_empty() {
            continue;
        }

        let px_size = (label.font_size_pt as f32 * scale).clamp(1.0, 512.0);
        let anchor_x = label.x_pt as f32 * scale;
        let anchor_y = label.y_pt as f32 * scale;
        if !anchor_x.is_finite()
            || !anchor_y.is_finite()
            || anchor_x < -max_coord_x
            || anchor_x > max_coord_x
            || anchor_y < -max_coord_y
            || anchor_y > max_coord_y
        {
            continue;
        }

        let n_lines = lines.len().max(1);
        let ls = label
            .linespacing
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(DEFAULT_LINESPACING) as f32;
        let line_height = px_size * ls;
        let total_offset = (n_lines.saturating_sub(1) as f32) * 0.5 * line_height;

        let mut placed = Vec::with_capacity(label.text.len());
        let mut px_primitives: Vec<MathPrimitive> = Vec::new();
        let mut min_lx = i32::MAX;
        let mut min_ly = i32::MAX;
        let mut max_lx = i32::MIN;
        let mut max_ly = i32::MIN;

        if wgpu_has_rich_mathtext(&label.text) {
            let layout = layout_mathtext_with_linespacing_styled(
                &label.text,
                label.font_size_pt,
                matches!(label.weight, FontWeight::Bold),
                label.italic,
                ls as f64,
                font_family,
            );
            for (line_idx, line) in layout.lines.iter().enumerate() {
                let base_y_px = (layout.line_baselines_pt[line_idx] as f32) * scale;
                let line_w_px = (line.width_pt as f32) * scale;
                let start_x = match label.align {
                    TextAlign::Left => 0.0,
                    TextAlign::Center => -0.5 * line_w_px,
                    TextAlign::Right => -line_w_px,
                };

                for span in &line.spans {
                    if span.text.is_empty() {
                        continue;
                    }
                    let run_px = (span.font_size_pt as f32 * scale).clamp(1.0, 512.0);
                    let run_size_key = (run_px * 16.0).round() as u32;
                    let mut pen_x = start_x + (span.x_pt as f32) * scale;
                    let baseline_y = base_y_px + (span.baseline_y_pt as f32) * scale;
                    let mut prev_ch: Option<(u8, char)> = None;
                    let mut last_base_box: Option<(f32, f32)> = None;

                    for ch in span.text.chars() {
                        let (font_slot, font) = fonts.font_for_char_styled(span.font_style, ch);
                        if is_combining_mark(ch) {
                            let key = (font_slot, ch, run_size_key);
                            let (metrics, _) = glyph_cache
                                .entry(key)
                                .or_insert_with(|| font.rasterize(ch, run_px));
                            if metrics.width > 0 && metrics.height > 0 {
                                let (gx, gy) = if let Some((bcx, btop)) = last_base_box {
                                    let x = (bcx - 0.5 * metrics.width as f32).round() as i32;
                                    let gap = (run_px * 0.08).clamp(1.0, 3.0);
                                    let y = (btop - metrics.height as f32 - gap).round() as i32;
                                    (x, y)
                                } else {
                                    let x = (pen_x + metrics.xmin as f32).round() as i32;
                                    let y = (baseline_y
                                        - (metrics.ymin + metrics.height as i32) as f32)
                                        .round() as i32;
                                    (x, y)
                                };
                                min_lx = min_lx.min(gx);
                                min_ly = min_ly.min(gy);
                                max_lx = max_lx.max(gx + metrics.width as i32);
                                max_ly = max_ly.max(gy + metrics.height as i32);
                                placed.push(PlacedGlyph {
                                    lx: gx,
                                    ly: gy,
                                    width: metrics.width,
                                    height: metrics.height,
                                    key,
                                });
                            }
                            continue;
                        }
                        if let Some((prev_slot, prev)) = prev_ch
                            && prev_slot == font_slot
                            && let Some(kern) = font.horizontal_kern(prev, ch, run_px)
                        {
                            pen_x += kern;
                        }
                        let key = (font_slot, ch, run_size_key);
                        let (metrics, _) = glyph_cache
                            .entry(key)
                            .or_insert_with(|| font.rasterize(ch, run_px));
                        if metrics.width > 0 && metrics.height > 0 {
                            let gx = (pen_x + metrics.xmin as f32).round() as i32;
                            let gy = (baseline_y - (metrics.ymin + metrics.height as i32) as f32)
                                .round() as i32;
                            min_lx = min_lx.min(gx);
                            min_ly = min_ly.min(gy);
                            max_lx = max_lx.max(gx + metrics.width as i32);
                            max_ly = max_ly.max(gy + metrics.height as i32);
                            last_base_box =
                                Some((gx as f32 + 0.5 * metrics.width as f32, gy as f32));
                            placed.push(PlacedGlyph {
                                lx: gx,
                                ly: gy,
                                width: metrics.width,
                                height: metrics.height,
                                key,
                            });
                        } else {
                            last_base_box = None;
                        }
                        pen_x += metrics.advance_width;
                        prev_ch = Some((font_slot, ch));
                    }
                }

                let sf = scale as f64;
                let ox_f = start_x as f64;
                let oy_f = base_y_px as f64;
                for prim in &line.primitives {
                    match prim {
                        MathPrimitive::Rule {
                            x0,
                            y: py,
                            x1,
                            thickness,
                        } => {
                            let px0 = ox_f + x0 * sf;
                            let px1 = ox_f + x1 * sf;
                            let py0 = oy_f + py * sf;
                            let t = (thickness * sf).max(1.0);
                            min_lx = min_lx.min(px0.min(px1).floor() as i32 - 1);
                            max_lx = max_lx.max(px0.max(px1).ceil() as i32 + 1);
                            min_ly = min_ly.min((py0 - 0.5 * t).floor() as i32 - 1);
                            max_ly = max_ly.max((py0 + 0.5 * t).ceil() as i32 + 1);
                            px_primitives.push(MathPrimitive::Rule {
                                x0: px0,
                                y: py0,
                                x1: px1,
                                thickness: t,
                            });
                        }
                        MathPrimitive::Polyline {
                            points,
                            stroke_width,
                        } => {
                            let sw = (stroke_width * sf).max(1.0);
                            let r = (0.5 * sw).ceil() as i32 + 1;
                            let mut pts = Vec::with_capacity(points.len());
                            for &(px, py) in points {
                                let sx = ox_f + px * sf;
                                let sy = oy_f + py * sf;
                                min_lx = min_lx.min(sx.floor() as i32 - r);
                                max_lx = max_lx.max(sx.ceil() as i32 + r);
                                min_ly = min_ly.min(sy.floor() as i32 - r);
                                max_ly = max_ly.max(sy.ceil() as i32 + r);
                                pts.push((sx, sy));
                            }
                            px_primitives.push(MathPrimitive::Polyline {
                                points: pts,
                                stroke_width: sw,
                            });
                        }
                        MathPrimitive::Dot { cx, cy, radius } => {
                            let sx = ox_f + cx * sf;
                            let sy = oy_f + cy * sf;
                            let rad = (radius * sf).max(0.8);
                            let r = rad.ceil() as i32 + 1;
                            min_lx = min_lx.min(sx.floor() as i32 - r);
                            max_lx = max_lx.max(sx.ceil() as i32 + r);
                            min_ly = min_ly.min(sy.floor() as i32 - r);
                            max_ly = max_ly.max(sy.ceil() as i32 + r);
                            px_primitives.push(MathPrimitive::Dot {
                                cx: sx,
                                cy: sy,
                                radius: rad,
                            });
                        }
                    }
                }
            }
        } else {
            for (line_idx, line_runs) in lines.iter().enumerate() {
                if line_runs.is_empty() {
                    continue;
                }
                let line_w = measure_runs_width_px_styled(
                    fonts.as_ref(),
                    label.weight,
                    label.italic,
                    line_runs,
                    px_size,
                );
                let start_x = match label.align {
                    TextAlign::Left => 0.0,
                    TextAlign::Center => -0.5 * line_w,
                    TextAlign::Right => -line_w,
                };
                let line_center_y = -total_offset + (line_idx as f32) * line_height;
                let base_baseline_y = line_center_y + 0.34 * px_size;

                let mut pen_x = start_x;
                for run in line_runs {
                    let (run_px, y_off_px) = match run.style {
                        MathRunStyle::Normal => (px_size, 0.0_f32),
                        MathRunStyle::Superscript => {
                            ((px_size * 0.70).clamp(1.0, 512.0), -0.32 * px_size)
                        }
                        MathRunStyle::Subscript => {
                            ((px_size * 0.70).clamp(1.0, 512.0), 0.24 * px_size)
                        }
                    };
                    let eff_italic = run.effective_italic(label.italic);
                    let run_math_style =
                        match (matches!(label.weight, FontWeight::Bold), eff_italic) {
                            (false, false) => MathFontStyle::Normal,
                            (true, false) => MathFontStyle::Bold,
                            (false, true) => MathFontStyle::Italic,
                            (true, true) => MathFontStyle::BoldItalic,
                        };
                    let run_size_key = (run_px * 16.0).round() as u32;
                    let baseline_y = base_baseline_y + y_off_px;
                    let mut prev_ch: Option<(u8, char)> = None;
                    let mut last_base_box: Option<(f32, f32)> = None; // (center_x, top_y)

                    for ch in run.text.chars() {
                        let (font_slot, font) = fonts.font_for_char_styled(run_math_style, ch);
                        if is_combining_mark(ch) {
                            let key = (font_slot, ch, run_size_key);
                            let (metrics, _) = glyph_cache
                                .entry(key)
                                .or_insert_with(|| font.rasterize(ch, run_px));
                            if metrics.width > 0 && metrics.height > 0 {
                                let (gx, gy) = if let Some((bcx, btop)) = last_base_box {
                                    let x = (bcx - 0.5 * metrics.width as f32).round() as i32;
                                    let gap = (run_px * 0.08).clamp(1.0, 3.0);
                                    let y = (btop - metrics.height as f32 - gap).round() as i32;
                                    (x, y)
                                } else {
                                    let x = (pen_x + metrics.xmin as f32).round() as i32;
                                    let y = (baseline_y
                                        - (metrics.ymin + metrics.height as i32) as f32)
                                        .round() as i32;
                                    (x, y)
                                };
                                min_lx = min_lx.min(gx);
                                min_ly = min_ly.min(gy);
                                max_lx = max_lx.max(gx + metrics.width as i32);
                                max_ly = max_ly.max(gy + metrics.height as i32);
                                placed.push(PlacedGlyph {
                                    lx: gx,
                                    ly: gy,
                                    width: metrics.width,
                                    height: metrics.height,
                                    key,
                                });
                            }
                            continue;
                        }

                        if let Some((prev_slot, prev)) = prev_ch
                            && prev_slot == font_slot
                            && let Some(kern) = font.horizontal_kern(prev, ch, run_px)
                        {
                            pen_x += kern;
                        }
                        let key = (font_slot, ch, run_size_key);
                        let (metrics, _) = glyph_cache
                            .entry(key)
                            .or_insert_with(|| font.rasterize(ch, run_px));

                        if metrics.width > 0 && metrics.height > 0 {
                            let gx = (pen_x + metrics.xmin as f32).round() as i32;
                            let gy = (baseline_y - (metrics.ymin + metrics.height as i32) as f32)
                                .round() as i32;
                            min_lx = min_lx.min(gx);
                            min_ly = min_ly.min(gy);
                            max_lx = max_lx.max(gx + metrics.width as i32);
                            max_ly = max_ly.max(gy + metrics.height as i32);
                            last_base_box =
                                Some((gx as f32 + 0.5 * metrics.width as f32, gy as f32));
                            placed.push(PlacedGlyph {
                                lx: gx,
                                ly: gy,
                                width: metrics.width,
                                height: metrics.height,
                                key,
                            });
                        } else {
                            last_base_box = None;
                        }

                        pen_x += metrics.advance_width;
                        prev_ch = Some((font_slot, ch));
                    }
                }
            }
        }

        if (placed.is_empty() && px_primitives.is_empty()) || min_lx >= max_lx || min_ly >= max_ly {
            continue;
        }

        let [raw_r, g8, raw_b, a8] = label.color.to_rgba8();
        let (r8, b8) = if bgra { (raw_b, raw_r) } else { (raw_r, raw_b) };
        let label_alpha = a8 as f32 / 255.0;
        let rot = if label.rotation_deg.is_finite() {
            label.rotation_deg
        } else {
            0.0
        };
        if let Some(bbox) = label.bbox {
            let pad_x_px = (bbox.pad_x_pt as f32 * scale).max(0.0);
            let pad_y_px = (bbox.pad_y_pt as f32 * scale).max(0.0);
            let rx0 = anchor_x + min_lx as f32 - pad_x_px;
            let ry0 = anchor_y + min_ly as f32 - pad_y_px;
            let rx1 = anchor_x + max_lx as f32 + pad_x_px;
            let ry1 = anchor_y + max_ly as f32 + pad_y_px;
            let rad_px = (bbox.radius_pt as f32 * scale).max(0.0);
            let lw_px = (bbox.linewidth_pt as f32 * scale).max(0.0);
            blit_rounded_bbox(
                pixels,
                width,
                height,
                rx0,
                ry0,
                rx1,
                ry1,
                rad_px,
                lw_px,
                bbox.facecolor,
                bbox.edgecolor,
                bgra,
                target,
            );
        }
        let halo_info = label.border_color.and_then(|bc| {
            if bc.a.is_finite()
                && bc.a > 0.0
                && label.border_width_pt.is_finite()
                && label.border_width_pt > 0.0
            {
                let [hr_raw, hg8, hb_raw, ha8] = bc.to_rgba8();
                let (hr8, hb8) = if bgra {
                    (hb_raw, hr_raw)
                } else {
                    (hr_raw, hb_raw)
                };
                let bw_px = (label.border_width_pt as f32 * scale).clamp(0.5, 24.0);
                Some((hr8, hg8, hb8, ha8 as f32 / 255.0, bw_px))
            } else {
                None
            }
        });

        if halo_info.is_none() && rot.abs() < 1e-4 && px_primitives.is_empty() {
            let ax = anchor_x.round() as i32;
            let ay = anchor_y.round() as i32;
            for g in &placed {
                let (_, bitmap) = &glyph_cache[&g.key];
                blit_glyph_unrotated(
                    pixels,
                    width,
                    height,
                    bitmap,
                    g.width,
                    g.height,
                    ax + g.lx,
                    ay + g.ly,
                    r8,
                    g8,
                    b8,
                    label_alpha,
                    target,
                );
            }
        } else {
            // Render local mask with padding (expanded for halo stroke or 1px for rotated sampling).
            let pad = halo_info
                .map(|(_, _, _, _, bw_px)| (bw_px.ceil() as i32) + 2)
                .unwrap_or(1);
            let ox = min_lx.saturating_sub(pad);
            let oy = min_ly.saturating_sub(pad);
            let raw_w = max_lx.saturating_sub(min_lx).saturating_add(2 * pad);
            let raw_h = max_ly.saturating_sub(min_ly).saturating_add(2 * pad);
            if raw_w <= 0 || raw_h <= 0 || raw_w > 16384 || raw_h > 16384 {
                continue;
            }
            let mask_w = raw_w as usize;
            let mask_h = raw_h as usize;
            let Some(mask_len) = mask_w.checked_mul(mask_h) else {
                continue;
            };
            let mut mask = vec![0u8; mask_len];

            for g in &placed {
                let (_, bitmap) = &glyph_cache[&g.key];
                let bx0 = (g.lx - ox) as usize;
                let by0 = (g.ly - oy) as usize;
                for row in 0..g.height {
                    let dst_row = (by0 + row) * mask_w;
                    let src_row = row * g.width;
                    for col in 0..g.width {
                        let cov = bitmap[src_row + col];
                        if cov > mask[dst_row + bx0 + col] {
                            mask[dst_row + bx0 + col] = cov;
                        }
                    }
                }
            }

            for prim in &px_primitives {
                rasterize_math_primitive_into_mask(&mut mask, mask_w, mask_h, ox, oy, prim);
            }

            let halo_mask =
                halo_info.map(|(_, _, _, _, bw_px)| dilate_mask(&mask, mask_w, mask_h, bw_px));

            if rot.abs() < 1e-4 {
                let ax = anchor_x.round() as i32;
                let ay = anchor_y.round() as i32;
                if let (Some((hr, hg, hb, ha, _)), Some(hm)) = (halo_info, &halo_mask) {
                    blit_glyph_unrotated(
                        pixels,
                        width,
                        height,
                        hm,
                        mask_w,
                        mask_h,
                        ax + ox,
                        ay + oy,
                        hr,
                        hg,
                        hb,
                        ha,
                        target,
                    );
                }
                if !px_primitives.is_empty() {
                    blit_glyph_unrotated(
                        pixels,
                        width,
                        height,
                        &mask,
                        mask_w,
                        mask_h,
                        ax + ox,
                        ay + oy,
                        r8,
                        g8,
                        b8,
                        label_alpha,
                        target,
                    );
                } else {
                    for g in &placed {
                        let (_, bitmap) = &glyph_cache[&g.key];
                        blit_glyph_unrotated(
                            pixels,
                            width,
                            height,
                            bitmap,
                            g.width,
                            g.height,
                            ax + g.lx,
                            ay + g.ly,
                            r8,
                            g8,
                            b8,
                            label_alpha,
                            target,
                        );
                    }
                }
            } else if (rot + 90.0).abs() < 1e-4 {
                let ax = anchor_x.round() as i32;
                let ay = anchor_y.round() as i32;
                if let (Some((hr, hg, hb, ha, _)), Some(hm)) = (halo_info, &halo_mask) {
                    blit_mask_rot_neg90(
                        pixels, width, height, hm, mask_w, mask_h, ox, oy, ax, ay, hr, hg, hb, ha,
                        target,
                    );
                }
                blit_mask_rot_neg90(
                    pixels,
                    width,
                    height,
                    &mask,
                    mask_w,
                    mask_h,
                    ox,
                    oy,
                    ax,
                    ay,
                    r8,
                    g8,
                    b8,
                    label_alpha,
                    target,
                );
            } else {
                let theta = rot.to_radians() as f32;
                if let (Some((hr, hg, hb, ha, _)), Some(hm)) = (halo_info, &halo_mask) {
                    blit_rotated_mask(
                        pixels, width, height, hm, mask_w, mask_h, ox as f32, oy as f32, anchor_x,
                        anchor_y, theta, hr, hg, hb, ha, target,
                    );
                }
                blit_rotated_mask(
                    pixels,
                    width,
                    height,
                    &mask,
                    mask_w,
                    mask_h,
                    ox as f32,
                    oy as f32,
                    anchor_x,
                    anchor_y,
                    theta,
                    r8,
                    g8,
                    b8,
                    label_alpha,
                    target,
                );
            }
        }
    }

    Ok(())
}

fn rasterize_math_primitive_into_mask(
    mask: &mut [u8],
    mask_w: usize,
    mask_h: usize,
    ox: i32,
    oy: i32,
    prim: &MathPrimitive,
) {
    let mut plot_cov = |mx: i32, my: i32, cov: f32| {
        if mx < 0 || my < 0 || (mx as usize) >= mask_w || (my as usize) >= mask_h {
            return;
        }
        let v = (cov.clamp(0.0, 1.0) * 255.0).round() as u8;
        let idx = (my as usize) * mask_w + (mx as usize);
        if v > mask[idx] {
            mask[idx] = v;
        }
    };

    match prim {
        MathPrimitive::Rule {
            x0,
            y,
            x1,
            thickness,
        } => {
            let lx0 = x0.min(*x1) as f32 - ox as f32;
            let lx1 = x0.max(*x1) as f32 - ox as f32;
            let half_t = (*thickness as f32 * 0.5).max(0.5);
            let ly0 = (*y as f32 - oy as f32) - half_t;
            let ly1 = (*y as f32 - oy as f32) + half_t;
            let ix0 = (lx0.floor() as i32).max(0);
            let ix1 = (lx1.ceil() as i32).min(mask_w as i32 - 1);
            let iy0 = (ly0.floor() as i32).max(0);
            let iy1 = (ly1.ceil() as i32).min(mask_h as i32 - 1);
            for my in iy0..=iy1 {
                let cy0 = (my as f32).max(ly0);
                let cy1 = (my as f32 + 1.0).min(ly1);
                let cov_y = (cy1 - cy0).clamp(0.0, 1.0);
                if cov_y <= 0.0 {
                    continue;
                }
                for mx in ix0..=ix1 {
                    let cx0 = (mx as f32).max(lx0);
                    let cx1 = (mx as f32 + 1.0).min(lx1);
                    let cov_x = (cx1 - cx0).clamp(0.0, 1.0);
                    plot_cov(mx, my, cov_x * cov_y);
                }
            }
        }
        MathPrimitive::Polyline {
            points,
            stroke_width,
        } => {
            let half_w = (*stroke_width as f32 * 0.5).max(0.5);
            let r_pad = half_w + 1.0;
            for seg in points.windows(2) {
                let ax = seg[0].0 as f32 - ox as f32;
                let ay = seg[0].1 as f32 - oy as f32;
                let bx = seg[1].0 as f32 - ox as f32;
                let by = seg[1].1 as f32 - oy as f32;
                let abx = bx - ax;
                let aby = by - ay;
                let ab_len2 = abx * abx + aby * aby;
                let ix0 = (ax.min(bx) - r_pad).floor() as i32;
                let ix1 = (ax.max(bx) + r_pad).ceil() as i32;
                let iy0 = (ay.min(by) - r_pad).floor() as i32;
                let iy1 = (ay.max(by) + r_pad).ceil() as i32;
                for my in iy0.max(0)..=iy1.min(mask_h as i32 - 1) {
                    let py = my as f32 + 0.5;
                    for mx in ix0.max(0)..=ix1.min(mask_w as i32 - 1) {
                        let px = mx as f32 + 0.5;
                        let t = if ab_len2 > 1e-8 {
                            (((px - ax) * abx + (py - ay) * aby) / ab_len2).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let dx = px - (ax + t * abx);
                        let dy = py - (ay + t * aby);
                        let dist = (dx * dx + dy * dy).sqrt();
                        let cov = (half_w + 0.5 - dist).clamp(0.0, 1.0);
                        if cov > 0.0 {
                            plot_cov(mx, my, cov);
                        }
                    }
                }
            }
        }
        MathPrimitive::Dot { cx, cy, radius } => {
            let lcx = *cx as f32 - ox as f32;
            let lcy = *cy as f32 - oy as f32;
            let r = (*radius as f32).max(0.6);
            let ix0 = (lcx - r - 1.0).floor() as i32;
            let ix1 = (lcx + r + 1.0).ceil() as i32;
            let iy0 = (lcy - r - 1.0).floor() as i32;
            let iy1 = (lcy + r + 1.0).ceil() as i32;
            for my in iy0.max(0)..=iy1.min(mask_h as i32 - 1) {
                let py = my as f32 + 0.5;
                for mx in ix0.max(0)..=ix1.min(mask_w as i32 - 1) {
                    let px = mx as f32 + 0.5;
                    let dist = ((px - lcx).powi(2) + (py - lcy).powi(2)).sqrt();
                    let cov = (r + 0.5 - dist).clamp(0.0, 1.0);
                    if cov > 0.0 {
                        plot_cov(mx, my, cov);
                    }
                }
            }
        }
    }
}

fn dilate_mask(src: &[u8], w: usize, h: usize, radius_px: f32) -> Vec<u8> {
    let mut dst = vec![0u8; w * h];
    let r_ceil = radius_px.ceil() as i32;
    let r_edge = radius_px + 0.5;
    let mut offsets: Vec<(i32, i32, f32)> = Vec::new();
    for dy in -r_ceil..=r_ceil {
        for dx in -r_ceil..=r_ceil {
            let d = ((dx * dx + dy * dy) as f32).sqrt();
            if d <= r_edge {
                let weight = (r_edge - d).clamp(0.0, 1.0);
                offsets.push((dx, dy, weight));
            }
        }
    }
    for y in 0..h {
        for x in 0..w {
            let sc = src[y * w + x];
            if sc == 0 {
                continue;
            }
            let sc_f = sc as f32;
            for &(dx, dy, weight) in &offsets {
                let nx = x as i32 + dx;
                let ny = y as i32 + dy;
                if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                    let val = (sc_f * weight).round().clamp(0.0, 255.0) as u8;
                    let idx = (ny as usize) * w + (nx as usize);
                    if val > dst[idx] {
                        dst[idx] = val;
                    }
                }
            }
        }
    }
    dst
}

#[allow(clippy::too_many_arguments)]
fn blit_mask_rot_neg90(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    mask: &[u8],
    mask_w: usize,
    mask_h: usize,
    ox: i32,
    oy: i32,
    ax: i32,
    ay: i32,
    r8: u8,
    g8: u8,
    b8: u8,
    label_alpha: f32,
    target: BlendTarget<'_>,
) {
    for my in 0..mask_h {
        let ly = oy + my as i32;
        let px = ax + ly;
        if px < 0 || px >= width as i32 {
            continue;
        }
        for mx in 0..mask_w {
            let cov = mask[my * mask_w + mx];
            if cov == 0 {
                continue;
            }
            let lx = ox + mx as i32;
            let py = ay - lx;
            if py < 0 || py >= height as i32 {
                continue;
            }
            blend_pixel(
                pixels,
                width,
                px as u32,
                py as u32,
                r8,
                g8,
                b8,
                (cov as f32 / 255.0) * label_alpha,
                target,
            );
        }
    }
}

fn measure_line_width_px_styled(
    fonts: &FontPack,
    style: MathFontStyle,
    line: &str,
    px_size: f32,
) -> f32 {
    let mut w = 0.0_f32;
    let mut prev: Option<(u8, char)> = None;
    for ch in line.chars() {
        if is_combining_mark(ch) {
            continue;
        }
        let (slot, font) = fonts.font_for_char_styled(style, ch);
        if let Some((ps, p)) = prev
            && ps == slot
            && let Some(kern) = font.horizontal_kern(p, ch, px_size)
        {
            w += kern;
        }
        w += font.metrics(ch, px_size).advance_width;
        prev = Some((slot, ch));
    }
    w
}

fn measure_runs_width_px_styled(
    fonts: &FontPack,
    weight: FontWeight,
    base_italic: bool,
    runs: &[MathRun],
    px_size: f32,
) -> f32 {
    let bold = matches!(weight, FontWeight::Bold);
    let mut w = 0.0_f32;
    for run in runs {
        let run_px = match run.style {
            MathRunStyle::Normal => px_size,
            MathRunStyle::Superscript | MathRunStyle::Subscript => {
                (px_size * 0.70).clamp(1.0, 512.0)
            }
        };
        let eff_italic = run.effective_italic(base_italic);
        let style = match (bold, eff_italic) {
            (false, false) => MathFontStyle::Normal,
            (true, false) => MathFontStyle::Bold,
            (false, true) => MathFontStyle::Italic,
            (true, true) => MathFontStyle::BoldItalic,
        };
        w += measure_line_width_px_styled(fonts, style, &run.text, run_px);
    }
    w
}

#[allow(clippy::too_many_arguments)]
fn blit_glyph_unrotated(
    pixels: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    bitmap: &[u8],
    gw: usize,
    gh: usize,
    dst_x: i32,
    dst_y: i32,
    r: u8,
    g: u8,
    b: u8,
    label_alpha: f32,
    target: BlendTarget<'_>,
) {
    let x_start = (-dst_x).max(0) as usize;
    let y_start = (-dst_y).max(0) as usize;
    let x_end = ((buf_w as i32 - dst_x).max(0) as usize).min(gw);
    let y_end = ((buf_h as i32 - dst_y).max(0) as usize).min(gh);
    if x_start >= x_end || y_start >= y_end {
        return;
    }
    for row in y_start..y_end {
        let py = (dst_y + row as i32) as u32;
        let src_off = row * gw;
        for col in x_start..x_end {
            let cov = bitmap[src_off + col];
            if cov == 0 {
                continue;
            }
            let px = (dst_x + col as i32) as u32;
            blend_pixel(
                pixels,
                buf_w,
                px,
                py,
                r,
                g,
                b,
                (cov as f32 / 255.0) * label_alpha,
                target,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn blit_rotated_mask(
    pixels: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    mask: &[u8],
    mask_w: usize,
    mask_h: usize,
    ox: f32,
    oy: f32,
    anchor_x: f32,
    anchor_y: f32,
    theta: f32,
    r: u8,
    g: u8,
    b: u8,
    label_alpha: f32,
    target: BlendTarget<'_>,
) {
    let (sin_t, cos_t) = theta.sin_cos();
    let corners = [
        (ox, oy),
        (ox + mask_w as f32, oy),
        (ox, oy + mask_h as f32),
        (ox + mask_w as f32, oy + mask_h as f32),
    ];
    let mut dmin_x = f32::INFINITY;
    let mut dmin_y = f32::INFINITY;
    let mut dmax_x = f32::NEG_INFINITY;
    let mut dmax_y = f32::NEG_INFINITY;
    for (lx, ly) in corners {
        let px = anchor_x + lx * cos_t - ly * sin_t;
        let py = anchor_y + lx * sin_t + ly * cos_t;
        dmin_x = dmin_x.min(px);
        dmin_y = dmin_y.min(py);
        dmax_x = dmax_x.max(px);
        dmax_y = dmax_y.max(py);
    }

    let x0 = (dmin_x.floor() as i32).max(0);
    let y0 = (dmin_y.floor() as i32).max(0);
    let x1 = (dmax_x.ceil() as i32).min(buf_w as i32 - 1);
    let y1 = (dmax_y.ceil() as i32).min(buf_h as i32 - 1);
    if x0 > x1 || y0 > y1 {
        return;
    }

    for py in y0..=y1 {
        let vy = py as f32 - anchor_y;
        for px in x0..=x1 {
            let vx = px as f32 - anchor_x;
            let lx = vx * cos_t + vy * sin_t - ox;
            let ly = -vx * sin_t + vy * cos_t - oy;
            if lx < -0.5 || ly < -0.5 || lx > mask_w as f32 - 0.5 || ly > mask_h as f32 - 0.5 {
                continue;
            }
            let cov = sample_mask_bilinear(mask, mask_w, mask_h, lx, ly);
            if cov > 0.002 {
                blend_pixel(
                    pixels,
                    buf_w,
                    px as u32,
                    py as u32,
                    r,
                    g,
                    b,
                    cov * label_alpha,
                    target,
                );
            }
        }
    }
}

#[inline]
fn sample_mask_bilinear(mask: &[u8], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let x0 = x.floor() as i32;
    let y0 = y.floor() as i32;
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;

    let get = |ix: i32, iy: i32| -> f32 {
        if ix < 0 || iy < 0 || ix >= w as i32 || iy >= h as i32 {
            0.0
        } else {
            mask[iy as usize * w + ix as usize] as f32 / 255.0
        }
    };

    let v00 = get(x0, y0);
    let v10 = get(x0 + 1, y0);
    let v01 = get(x0, y0 + 1);
    let v11 = get(x0 + 1, y0 + 1);

    let top = v00 + fx * (v10 - v00);
    let bot = v01 + fx * (v11 - v01);
    top + fy * (bot - top)
}

#[allow(clippy::too_many_arguments)]
fn blit_rounded_bbox(
    pixels: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    radius: f32,
    linewidth: f32,
    facecolor: Color,
    edgecolor: Color,
    bgra: bool,
    target: BlendTarget<'_>,
) {
    let w = x1 - x0;
    let h = y1 - y0;
    if w <= 0.0 || h <= 0.0 || buf_w == 0 || buf_h == 0 {
        return;
    }
    let cx = 0.5 * (x0 + x1);
    let cy = 0.5 * (y0 + y1);
    let hx = 0.5 * w;
    let hy = 0.5 * h;
    let rad = radius.min(hx).min(hy).max(0.0);
    let half_lw = 0.5 * linewidth.max(0.0);
    let margin = half_lw + 1.5;

    let px_min = ((x0 - margin).floor() as i32).max(0) as u32;
    let py_min = ((y0 - margin).floor() as i32).max(0) as u32;
    let px_max = ((x1 + margin).ceil() as i32).min(buf_w as i32 - 1);
    let py_max = ((y1 + margin).ceil() as i32).min(buf_h as i32 - 1);
    if px_max < px_min as i32 || py_max < py_min as i32 {
        return;
    }

    let [fr_raw, fg8, fb_raw, fa8] = facecolor.to_rgba8();
    let (fr8, fb8) = if bgra {
        (fb_raw, fr_raw)
    } else {
        (fr_raw, fb_raw)
    };
    let fa = fa8 as f32 / 255.0;

    let [er_raw, eg8, eb_raw, ea8] = edgecolor.to_rgba8();
    let (er8, eb8) = if bgra {
        (eb_raw, er_raw)
    } else {
        (er_raw, eb_raw)
    };
    let ea = if linewidth > 0.0 {
        ea8 as f32 / 255.0
    } else {
        0.0
    };

    for py in py_min..=(py_max as u32) {
        let dy = (py as f32 + 0.5 - cy).abs() - (hy - rad);
        for px in px_min..=(px_max as u32) {
            let dx = (px as f32 + 0.5 - cx).abs() - (hx - rad);
            let ox = dx.max(0.0);
            let oy = dy.max(0.0);
            let sd = ox.hypot(oy) + dx.max(dy).min(0.0) - rad;

            if fa > 0.0 {
                let fill_cov = (0.5 - sd).clamp(0.0, 1.0);
                if fill_cov > 0.0 {
                    blend_pixel(pixels, buf_w, px, py, fr8, fg8, fb8, fill_cov * fa, target);
                }
            }
            if ea > 0.0 {
                let edge_dist = sd.abs() - half_lw;
                let edge_cov = (0.5 - edge_dist).clamp(0.0, 1.0);
                if edge_cov > 0.0 {
                    blend_pixel(pixels, buf_w, px, py, er8, eg8, eb8, edge_cov * ea, target);
                }
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn blend_pixel(
    pixels: &mut [u8],
    buf_w: u32,
    px: u32,
    py: u32,
    sr: u8,
    sg: u8,
    sb: u8,
    sa: f32,
    target: BlendTarget<'_>,
) {
    let mut sa = sa.clamp(0.0, 1.0);
    if sa <= 0.0 {
        return;
    }
    if let Some(cm) = target.clip_mask {
        let m = cm[(py * buf_w + px) as usize];
        if m == 0 {
            return;
        }
        if m < 255 {
            sa *= m as f32 / 255.0;
        }
    }
    let idx = ((py * buf_w + px) * 4) as usize;
    if target.premul {
        let inv = 1.0 - sa;
        let out_r = (sr as f32 * sa) + (pixels[idx] as f32 * inv);
        let out_g = (sg as f32 * sa) + (pixels[idx + 1] as f32 * inv);
        let out_b = (sb as f32 * sa) + (pixels[idx + 2] as f32 * inv);
        let out_a = 255.0 * sa + (pixels[idx + 3] as f32 * inv);
        let a_u8 = out_a.round().clamp(0.0, 255.0) as u8;
        pixels[idx] = (out_r.round().clamp(0.0, 255.0) as u8).min(a_u8);
        pixels[idx + 1] = (out_g.round().clamp(0.0, 255.0) as u8).min(a_u8);
        pixels[idx + 2] = (out_b.round().clamp(0.0, 255.0) as u8).min(a_u8);
        pixels[idx + 3] = a_u8;
        return;
    }
    let dr = pixels[idx] as f32;
    let dg = pixels[idx + 1] as f32;
    let db = pixels[idx + 2] as f32;
    let da = pixels[idx + 3] as f32 / 255.0;

    let inv = 1.0 - sa;
    let out_a = sa + da * inv;
    if out_a <= 1e-6 {
        return;
    }
    let out_r = ((sr as f32 * sa) + (dr * da * inv)) / out_a;
    let out_g = ((sg as f32 * sa) + (dg * da * inv)) / out_a;
    let out_b = ((sb as f32 * sa) + (db * da * inv)) / out_a;

    pixels[idx] = out_r.round().clamp(0.0, 255.0) as u8;
    pixels[idx + 1] = out_g.round().clamp(0.0, 255.0) as u8;
    pixels[idx + 2] = out_b.round().clamp(0.0, 255.0) as u8;
    pixels[idx + 3] = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TextFontRegistryGuard;

    impl Drop for TextFontRegistryGuard {
        fn drop(&mut self) {
            plotato_style::clear_registered_fonts();
        }
    }

    fn find_system_ttf() -> Option<std::path::PathBuf> {
        let candidates = [
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/noto/NotoSans-Regular.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            r"C:\Windows\Fonts\arial.ttf",
        ];
        candidates
            .iter()
            .map(std::path::PathBuf::from)
            .find(|p| p.is_file())
    }

    #[test]
    fn text_rasterizer_prioritizes_registered_fonts_and_invalidates_cache() {
        let _lock = crate::cpu::TEST_FONT_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        plotato_style::clear_registered_fonts();
        let _guard = TextFontRegistryGuard;

        // Invalid bytes fall back cleanly to system fonts.
        assert_eq!(
            plotato_style::register_font_bytes("InvalidWgpuFont", b"not-a-font".to_vec()),
            1
        );
        let fallback_pack = load_fonts();
        if !system_font_db().is_empty() {
            assert!(fallback_pack.is_some());
        }

        plotato_style::clear_registered_fonts();

        if let Some(sys_ttf) = find_system_ttf() {
            let raw_bytes = std::fs::read(&sys_ttf).unwrap();
            assert_eq!(
                plotato_style::register_font_bytes("CustomWgpuAlias", raw_bytes),
                1
            );

            let pack1 = load_fonts().expect("registered font should load");
            let pack2 = load_fonts().expect("cached font pack should load");
            assert!(Arc::ptr_eq(&pack1, &pack2));

            // Composite a label and confirm glyph cache tracks current generation.
            let mut pixels = vec![255u8; 160 * 60 * 4];
            let label = TextLabel {
                text: "Hello 42".into(),
                x_pt: 40.0,
                y_pt: 20.0,
                font_size_pt: 12.0,
                weight: FontWeight::Normal,
                color: Color::BLACK,
                align: TextAlign::Center,
                rotation_deg: 0.0,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
            };
            composite_labels(&mut pixels, 160, 60, &[label], 72.0).unwrap();
            let drawn = pixels.chunks_exact(4).filter(|p| p[0] < 240).count();
            assert!(drawn > 20, "expected rasterized text pixels, got {drawn}");

            plotato_style::clear_registered_fonts();
            assert_eq!(plotato_style::register_font_file(&sys_ttf).unwrap(), 1);
            let pack3 = load_fonts().expect("file-registered font should load");
            assert!(!Arc::ptr_eq(&pack1, &pack3));
        }
    }

    #[test]
    fn load_fonts_for_family_respects_token_order_for_serif_before_sans_fallback() {
        let _lock = crate::cpu::TEST_FONT_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        plotato_style::clear_registered_fonts();
        let _guard = TextFontRegistryGuard;

        // Only assert serif differentiation when the host actually has a serif font installed.
        let sys_db = system_font_db();
        let has_serif = SERIF_CANDIDATES
            .iter()
            .any(|&cand| query_family_font(sys_db, cand, fontdb::Weight::NORMAL).is_some());
        if !has_serif {
            return;
        }

        let sans_pack = load_fonts_for_family("sans-serif").expect("sans pack");
        let serif_only = load_fonts_for_family("serif").expect("serif-only pack");
        let serif_with_sans_fallback =
            load_fonts_for_family("serif, sans-serif").expect("serif, sans-serif pack");

        let (m_sans, bmp_sans) = sans_pack.regular.rasterize('R', 32.0);
        let (m_serif, bmp_serif) = serif_only.regular.rasterize('R', 32.0);
        let (m_combo, bmp_combo) = serif_with_sans_fallback.regular.rasterize('R', 32.0);

        assert_eq!(
            (m_combo.width, m_combo.height, bmp_combo.as_slice()),
            (m_serif.width, m_serif.height, bmp_serif.as_slice()),
            "`serif, sans-serif` must resolve installed Serif rather than falling back to Sans"
        );
        if (m_sans.width, m_sans.height, bmp_sans.as_slice())
            != (m_serif.width, m_serif.height, bmp_serif.as_slice())
        {
            assert_ne!(
                bmp_combo, bmp_sans,
                "`serif, sans-serif` unexpectedly rendered with Sans glyphs"
            );
        }

        // Also test explicit named serif followed by sans-serif fallback (e.g. DejaVu Serif)
        if let Some(&installed_serif) = SERIF_CANDIDATES
            .iter()
            .find(|&&cand| query_family_font(sys_db, cand, fontdb::Weight::NORMAL).is_some())
        {
            let spec_named = format!("{installed_serif}, Georgia, sans-serif");
            let named_only = load_fonts_for_family(installed_serif).expect("named serif");
            let named_combo = load_fonts_for_family(&spec_named).expect("named serif + fallback");
            let (_, bmp_only) = named_only.regular.rasterize('R', 32.0);
            let (_, bmp_named_combo) = named_combo.regular.rasterize('R', 32.0);
            assert_eq!(
                bmp_named_combo, bmp_only,
                "`{spec_named}` must resolve `{installed_serif}` rather than `sans-serif`"
            );
        }
    }

    #[test]
    fn wgpu_text_compositor_renders_rich_mathtext_primitives_and_glyphs() {
        let mut pixels = vec![255u8; 320 * 120 * 4];
        let label = TextLabel {
            text: r"$\mathbb{E}[\sqrt[3]{x^2+y^2}] = \begin{pmatrix} a & b \\ c & d \end{pmatrix} + \overline{z} + \frac{1}{2}$"
                .to_string(),
            x_pt: 160.0,
            y_pt: 60.0,
            font_size_pt: 12.0,
            weight: FontWeight::Normal,
            color: Color::BLACK,
            align: TextAlign::Center,
            rotation_deg: 0.0,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
        };
        composite_labels(&mut pixels, 320, 120, &[label], 72.0).unwrap();
        let dark_pixels = pixels
            .chunks_exact(4)
            .filter(|px| px[0] < 200 && px[1] < 200 && px[2] < 200)
            .count();
        assert!(
            dark_pixels > 150,
            "expected rich mathtext glyphs & vector strokes to paint > 150 dark pixels, got {dark_pixels}"
        );
    }
}
