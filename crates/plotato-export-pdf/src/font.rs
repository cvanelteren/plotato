//! System font discovery via `fontdb`, OpenType advance metrics, and text positioning for `krilla`.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use krilla::color::rgb;
use krilla::geom::{PathBuilder, Point, Rect as KRect, Transform};
use krilla::num::NormalizedF32;
use krilla::paint::{Fill, FillRule, LineCap, LineJoin, Stroke};
use krilla::surface::Surface;
use krilla::text::{Font, TextDirection};
use plotato_core::TextMode;
use plotato_layout::PositionedText;
use plotato_style::{
    Color, DEFAULT_LINESPACING, FontWeight, MathFontStyle, MathPrimitive, MathRun, MathRunStyle,
    TextAlign, TextVAlign, estimate_text_size, has_rich_mathtext, is_combining_mark,
    layout_mathtext_with_linespacing, layout_mathtext_with_linespacing_styled,
    parse_mathtext_lines, parse_plain_text_lines, valign_center_y_with_linespacing,
};

use crate::PdfError;

thread_local! {
    static ACTIVE_PDF_TEXT_MODE: Cell<TextMode> = const { Cell::new(TextMode::MathText) };
}

pub(crate) struct ActivePdfTextModeGuard {
    prev: TextMode,
}

impl ActivePdfTextModeGuard {
    pub(crate) fn set(mode: TextMode) -> Self {
        let prev = ACTIVE_PDF_TEXT_MODE.with(|cell| cell.replace(mode));
        Self { prev }
    }
}

impl Drop for ActivePdfTextModeGuard {
    fn drop(&mut self) {
        ACTIVE_PDF_TEXT_MODE.with(|cell| cell.set(self.prev));
    }
}

#[inline]
pub(crate) fn active_pdf_text_mode() -> TextMode {
    ACTIVE_PDF_TEXT_MODE.with(Cell::get)
}

#[inline]
fn pdf_parse_lines(text: &str) -> Vec<Vec<MathRun>> {
    if active_pdf_text_mode() == TextMode::Plain {
        parse_plain_text_lines(text)
    } else {
        parse_mathtext_lines(text)
    }
}

#[inline]
fn pdf_has_rich_mathtext(text: &str) -> bool {
    active_pdf_text_mode() == TextMode::MathText && has_rich_mathtext(text)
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

#[derive(Clone)]
pub(crate) struct LoadedFont {
    pub font: Font,
    metrics: Option<Arc<OpenTypeAdvance>>,
}

impl LoadedFont {
    #[inline]
    fn has_char(&self, ch: char) -> bool {
        self.metrics
            .as_ref()
            .is_none_or(|m| m.cmap.contains_key(&(ch as u32)))
    }

    fn measure_width(&self, text: &str, font_size: f64, bold: bool) -> f64 {
        if let Some(metrics) = &self.metrics {
            metrics.measure_width(text, font_size)
        } else {
            estimate_text_size(text, font_size, bold).0
        }
    }
}

pub(crate) struct FontPack {
    pub regular: LoadedFont,
    pub bold: LoadedFont,
    pub(crate) family_spec: String,
    user_db: Option<Arc<fontdb::Database>>,
    italic: OnceLock<Option<LoadedFont>>,
    bold_italic: OnceLock<Option<LoadedFont>>,
    mono: OnceLock<Option<LoadedFont>>,
    fallback_sans: OnceLock<Option<LoadedFont>>,
    fallback_sans_italic: OnceLock<Option<LoadedFont>>,
    fallback_math: OnceLock<Option<LoadedFont>>,
    fallback_cjk: OnceLock<Vec<LoadedFont>>,
}

impl FontPack {
    fn new(
        regular: LoadedFont,
        bold: LoadedFont,
        family_spec: String,
        user_db: Option<Arc<fontdb::Database>>,
    ) -> Self {
        Self {
            regular,
            bold,
            family_spec,
            user_db,
            italic: OnceLock::new(),
            bold_italic: OnceLock::new(),
            mono: OnceLock::new(),
            fallback_sans: OnceLock::new(),
            fallback_sans_italic: OnceLock::new(),
            fallback_math: OnceLock::new(),
            fallback_cjk: OnceLock::new(),
        }
    }
}

type CustomDefaultFontsCache = RwLock<Option<(u64, &'static FontPack)>>;
type FamilyFontsCache = RwLock<HashMap<(u64, String), &'static FontPack>>;
type RegisteredFontDbCache = RwLock<Option<(u64, Arc<fontdb::Database>)>>;

static FONT_DB: OnceLock<fontdb::Database> = OnceLock::new();
static DEFAULT_FONTS: OnceLock<Result<FontPack, String>> = OnceLock::new();
static CUSTOM_DEFAULT_FONTS: OnceLock<CustomDefaultFontsCache> = OnceLock::new();
static FAMILY_FONTS_CACHE: OnceLock<FamilyFontsCache> = OnceLock::new();
static REGISTERED_FONT_DB: OnceLock<RegisteredFontDbCache> = OnceLock::new();

fn system_font_db() -> &'static fontdb::Database {
    FONT_DB.get_or_init(|| {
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

fn load_system_default_fonts() -> Result<&'static FontPack, PdfError> {
    let res = DEFAULT_FONTS.get_or_init(|| {
        let db = system_font_db();
        let regular = load_best_font(db, fontdb::Weight::NORMAL).ok_or_else(|| {
            "no usable TrueType/OpenType font found in system font database".to_string()
        })?;
        let bold = load_best_font(db, fontdb::Weight::BOLD).unwrap_or_else(|| regular.clone());
        Ok(FontPack::new(regular, bold, String::new(), None))
    });
    match res {
        Ok(pack) => Ok(pack),
        Err(msg) => Err(PdfError::Generation(msg.clone())),
    }
}

fn load_best_font_with_user_priority(
    user_db: &fontdb::Database,
    sys_db: &fontdb::Database,
    weight: fontdb::Weight,
) -> Option<LoadedFont> {
    for &family in SANS_CANDIDATES {
        if let Some(loaded) = query_family_face(user_db, family, weight) {
            return Some(loaded);
        }
        let query = fontdb::Query {
            families: &[fontdb::Family::Name(family)],
            weight,
            stretch: fontdb::Stretch::Normal,
            style: fontdb::Style::Normal,
        };
        if let Some(id) = sys_db.query(&query)
            && let Some(loaded) = try_load_face(sys_db, id)
        {
            return Some(loaded);
        }
    }

    if let Some(loaded) = load_best_font(user_db, weight) {
        return Some(loaded);
    }
    load_best_font(sys_db, weight)
}

pub(crate) fn load_default_fonts() -> Result<&'static FontPack, PdfError> {
    let generation = plotato_style::font_registry_generation();
    if generation == 0 {
        return load_system_default_fonts();
    }

    let lock = CUSTOM_DEFAULT_FONTS.get_or_init(|| RwLock::new(None));
    if let Some((cached_gen, cached_pack)) = lock.read().unwrap_or_else(|e| e.into_inner()).as_ref()
        && *cached_gen == generation
    {
        return Ok(*cached_pack);
    }

    let mut guard = lock.write().unwrap_or_else(|e| e.into_inner());
    if let Some((cached_gen, cached_pack)) = guard.as_ref()
        && *cached_gen == generation
    {
        return Ok(*cached_pack);
    }

    let user_db = registered_font_db(generation);
    let pack: &'static FontPack = if user_db.is_empty() {
        load_system_default_fonts()?
    } else {
        let sys_db = system_font_db();
        let regular = load_best_font_with_user_priority(&user_db, sys_db, fontdb::Weight::NORMAL)
            .ok_or_else(|| {
            PdfError::Generation(
                "no usable TrueType/OpenType font found in registered or system fonts".to_string(),
            )
        })?;
        let bold = load_best_font_with_user_priority(&user_db, sys_db, fontdb::Weight::BOLD)
            .unwrap_or_else(|| regular.clone());
        Box::leak(Box::new(FontPack::new(
            regular,
            bold,
            String::new(),
            Some(user_db),
        )))
    };

    *guard = Some((generation, pack));
    Ok(pack)
}

fn load_font_for_family_spec(
    user_db: Option<&fontdb::Database>,
    sys_db: &fontdb::Database,
    family_spec: &str,
    weight: fontdb::Weight,
) -> Option<LoadedFont> {
    let query_name = |name: &str| -> Option<LoadedFont> {
        if let Some(udb) = user_db
            && let Some(loaded) = query_family_face(udb, name, weight)
        {
            return Some(loaded);
        }
        query_family_face(sys_db, name, weight)
    };
    let query_generic = |generic: fontdb::Family<'_>, candidates: &[&str]| -> Option<LoadedFont> {
        for &cand in candidates {
            if let Some(loaded) = query_name(cand) {
                return Some(loaded);
            }
        }
        let q = fontdb::Query {
            families: &[generic],
            weight,
            stretch: fontdb::Stretch::Normal,
            style: fontdb::Style::Normal,
        };
        if let Some(udb) = user_db
            && let Some(id) = udb.query(&q)
            && let Some(loaded) = try_load_face(udb, id)
        {
            return Some(loaded);
        }
        if let Some(id) = sys_db.query(&q)
            && let Some(loaded) = try_load_face(sys_db, id)
        {
            return Some(loaded);
        }
        None
    };

    for raw in family_spec.split(',') {
        let tok = raw.trim().trim_matches(|c| c == '\'' || c == '"');
        if tok.is_empty() {
            continue;
        }
        match tok.to_ascii_lowercase().as_str() {
            "serif" => {
                if let Some(f) = query_generic(fontdb::Family::Serif, SERIF_CANDIDATES) {
                    return Some(f);
                }
            }
            "sans-serif" | "sans" | "sans serif" => {
                if let Some(f) = query_generic(fontdb::Family::SansSerif, SANS_CANDIDATES) {
                    return Some(f);
                }
            }
            "monospace" | "mono" => {
                if let Some(f) = query_generic(fontdb::Family::Monospace, MONO_CANDIDATES) {
                    return Some(f);
                }
            }
            _ => {
                if let Some(f) = query_name(tok) {
                    return Some(f);
                }
            }
        }
    }
    None
}

/// Load a [`FontPack`] matching a theme's `font_family` (supporting comma-separated CSS/rc
/// stacks like `"STIXGeneral, DejaVu Serif, serif"`, `"serif"`, `"monospace"`, or custom names).
pub(crate) fn load_fonts_for_family(family_spec: &str) -> Result<&'static FontPack, PdfError> {
    let trimmed = family_spec.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("TeX Gyre Heros")
        || trimmed.eq_ignore_ascii_case("sans-serif")
    {
        return load_default_fonts();
    }

    let generation = plotato_style::font_registry_generation();
    let cache_key = (generation, trimmed.to_string());
    let lock = FAMILY_FONTS_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Some(&pack) = lock
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&cache_key)
    {
        return Ok(pack);
    }

    let sys_db = system_font_db();
    let user_db_arc = if generation > 0 {
        Some(registered_font_db(generation))
    } else {
        None
    };
    let user_db = user_db_arc.as_deref().filter(|db| !db.is_empty());

    let regular = load_font_for_family_spec(user_db, sys_db, trimmed, fontdb::Weight::NORMAL);
    let pack: &'static FontPack = if let Some(reg) = regular {
        let bold = load_font_for_family_spec(user_db, sys_db, trimmed, fontdb::Weight::BOLD)
            .unwrap_or_else(|| reg.clone());
        Box::leak(Box::new(FontPack::new(
            reg,
            bold,
            trimmed.to_string(),
            user_db_arc.filter(|db| !db.is_empty()),
        )))
    } else {
        load_default_fonts()?
    };

    lock.write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(cache_key, pack);
    Ok(pack)
}

fn query_family_face(
    db: &fontdb::Database,
    family: &str,
    weight: fontdb::Weight,
) -> Option<LoadedFont> {
    let query = fontdb::Query {
        families: &[fontdb::Family::Name(family)],
        weight,
        stretch: fontdb::Stretch::Normal,
        style: fontdb::Style::Normal,
    };
    if let Some(id) = db.query(&query)
        && let Some(loaded) = try_load_face(db, id)
    {
        return Some(loaded);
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
            && let Some(loaded) = try_load_face(db, face.id)
        {
            return Some(loaded);
        }
        if fallback_normal.is_none() && face.style == fontdb::Style::Normal {
            fallback_normal = Some(face.id);
        }
        if fallback_any.is_none() {
            fallback_any = Some(face.id);
        }
    }
    if let Some(id) = fallback_normal
        && let Some(loaded) = try_load_face(db, id)
    {
        return Some(loaded);
    }
    if let Some(id) = fallback_any
        && let Some(loaded) = try_load_face(db, id)
    {
        return Some(loaded);
    }
    None
}

fn try_load_face(db: &fontdb::Database, id: fontdb::ID) -> Option<LoadedFont> {
    db.with_face_data(id, |bytes, index| {
        let owned = Arc::new(bytes.to_vec());
        let font = Font::new(owned.clone().into(), index)?;
        let metrics = OpenTypeAdvance::parse(&owned, index).map(Arc::new);
        Some(LoadedFont { font, metrics })
    })
    .flatten()
}

fn load_best_font(db: &fontdb::Database, weight: fontdb::Weight) -> Option<LoadedFont> {
    for &family in SANS_CANDIDATES {
        let query = fontdb::Query {
            families: &[fontdb::Family::Name(family)],
            weight,
            stretch: fontdb::Stretch::Normal,
            style: fontdb::Style::Normal,
        };
        if let Some(id) = db.query(&query)
            && let Some(loaded) = try_load_face(db, id)
        {
            return Some(loaded);
        }
    }

    let generic_sans = fontdb::Query {
        families: &[fontdb::Family::SansSerif],
        weight,
        stretch: fontdb::Stretch::Normal,
        style: fontdb::Style::Normal,
    };
    if let Some(id) = db.query(&generic_sans)
        && let Some(loaded) = try_load_face(db, id)
    {
        return Some(loaded);
    }

    // Fallback: prefer matching weight + normal style, then any usable face in the DB.
    let mut best_fallback: Option<fontdb::ID> = None;
    for face in db.faces() {
        if face.style == fontdb::Style::Normal
            && face.weight == weight
            && let Some(loaded) = try_load_face(db, face.id)
        {
            return Some(loaded);
        }
        if best_fallback.is_none() && face.style == fontdb::Style::Normal {
            best_fallback = Some(face.id);
        }
    }
    if let Some(id) = best_fallback
        && let Some(loaded) = try_load_face(db, id)
    {
        return Some(loaded);
    }
    for face in db.faces() {
        if let Some(loaded) = try_load_face(db, face.id) {
            return Some(loaded);
        }
    }
    None
}

impl FontPack {
    #[inline]
    pub fn select(&self, weight: FontWeight) -> &LoadedFont {
        match weight {
            FontWeight::Bold => &self.bold,
            FontWeight::Normal | FontWeight::Medium => &self.regular,
        }
    }

    fn load_styled_face(&self, weight: fontdb::Weight, style: fontdb::Style) -> Option<LoadedFont> {
        let sys_db = system_font_db();
        let udb = self.user_db.as_deref();
        let try_in = |db: &fontdb::Database, fam: &str| -> Option<LoadedFont> {
            for st in [style, fontdb::Style::Oblique] {
                let q = fontdb::Query {
                    families: &[fontdb::Family::Name(fam)],
                    weight,
                    stretch: fontdb::Stretch::Normal,
                    style: st,
                };
                if let Some(id) = db.query(&q)
                    && let Some(loaded) = try_load_face(db, id)
                {
                    return Some(loaded);
                }
                if style == fontdb::Style::Normal {
                    break;
                }
            }
            None
        };
        if !self.family_spec.is_empty() {
            for raw in self.family_spec.split(',') {
                let tok = raw.trim().trim_matches(|c| c == '\'' || c == '"');
                if tok.is_empty() {
                    continue;
                }
                if let Some(u) = udb
                    && let Some(f) = try_in(u, tok)
                {
                    return Some(f);
                }
                if let Some(f) = try_in(sys_db, tok) {
                    return Some(f);
                }
            }
        }
        for &cand in SANS_CANDIDATES {
            if let Some(u) = udb
                && let Some(f) = try_in(u, cand)
            {
                return Some(f);
            }
            if let Some(f) = try_in(sys_db, cand) {
                return Some(f);
            }
        }
        None
    }

    fn select_math_style(&self, style: MathFontStyle) -> &LoadedFont {
        match style {
            MathFontStyle::Normal | MathFontStyle::Sans => &self.regular,
            MathFontStyle::Bold => &self.bold,
            MathFontStyle::Italic => self
                .italic
                .get_or_init(|| {
                    self.load_styled_face(fontdb::Weight::NORMAL, fontdb::Style::Italic)
                })
                .as_ref()
                .unwrap_or(&self.regular),
            MathFontStyle::BoldItalic => self
                .bold_italic
                .get_or_init(|| self.load_styled_face(fontdb::Weight::BOLD, fontdb::Style::Italic))
                .as_ref()
                .unwrap_or(&self.bold),
            MathFontStyle::Mono => self
                .mono
                .get_or_init(|| {
                    let sys_db = system_font_db();
                    for &cand in MONO_CANDIDATES {
                        if let Some(f) = query_family_face(sys_db, cand, fontdb::Weight::NORMAL) {
                            return Some(f);
                        }
                    }
                    None
                })
                .as_ref()
                .unwrap_or(&self.regular),
        }
    }

    fn fallback_sans_font(&self) -> Option<&LoadedFont> {
        self.fallback_sans
            .get_or_init(|| {
                let sys_db = system_font_db();
                for &cand in FALLBACK_SANS_CANDIDATES {
                    if let Some(f) = query_family_face(sys_db, cand, fontdb::Weight::NORMAL) {
                        return Some(f);
                    }
                }
                None
            })
            .as_ref()
    }

    fn fallback_sans_italic_font(&self) -> Option<&LoadedFont> {
        self.fallback_sans_italic
            .get_or_init(|| {
                let sys_db = system_font_db();
                for &cand in FALLBACK_SANS_CANDIDATES {
                    for st in [fontdb::Style::Italic, fontdb::Style::Oblique] {
                        let q = fontdb::Query {
                            families: &[fontdb::Family::Name(cand)],
                            weight: fontdb::Weight::NORMAL,
                            stretch: fontdb::Stretch::Normal,
                            style: st,
                        };
                        if let Some(id) = sys_db.query(&q)
                            && let Some(f) = try_load_face(sys_db, id)
                        {
                            return Some(f);
                        }
                    }
                }
                None
            })
            .as_ref()
    }

    fn fallback_math_font(&self) -> Option<&LoadedFont> {
        self.fallback_math
            .get_or_init(|| {
                let sys_db = system_font_db();
                for &cand in FALLBACK_MATH_CANDIDATES {
                    if let Some(f) = query_family_face(sys_db, cand, fontdb::Weight::NORMAL) {
                        return Some(f);
                    }
                }
                None
            })
            .as_ref()
    }

    fn fallback_cjk_fonts(&self) -> &[LoadedFont] {
        fn push_family(
            out: &mut Vec<LoadedFont>,
            seen_families: &mut Vec<String>,
            db: &fontdb::Database,
            fam: &str,
        ) {
            if out.len() >= 16 || seen_families.iter().any(|s| s.eq_ignore_ascii_case(fam)) {
                return;
            }
            if let Some(f) = query_family_face(db, fam, fontdb::Weight::NORMAL) {
                seen_families.push(fam.to_string());
                out.push(f);
            }
        }
        self.fallback_cjk.get_or_init(|| {
            let mut out = Vec::new();
            let mut seen_families: Vec<String> = Vec::new();
            if let Some(udb) = &self.user_db {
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

    fn pick_face_for_char_styled<'a>(
        &'a self,
        primary: &'a LoadedFont,
        ch: char,
        italic: bool,
    ) -> &'a LoadedFont {
        if primary.has_char(ch) {
            return primary;
        }
        if italic
            && let Some(fb) = self.fallback_sans_italic_font()
            && fb.has_char(ch)
        {
            return fb;
        }
        if let Some(fb) = self.fallback_sans_font()
            && fb.has_char(ch)
        {
            return fb;
        }
        if let Some(fb) = self.fallback_math_font()
            && fb.has_char(ch)
        {
            return fb;
        }
        if !ch.is_ascii() {
            for fb in self.fallback_cjk_fonts() {
                if fb.has_char(ch) {
                    return fb;
                }
            }
        }
        primary
    }

    fn pick_face_for_cluster_styled<'a>(
        &'a self,
        primary: &'a LoadedFont,
        cluster: &[char],
        italic: bool,
    ) -> &'a LoadedFont {
        if cluster.len() == 1 {
            return self.pick_face_for_char_styled(primary, cluster[0], italic);
        }
        // Keep base + combining mark clusters together in one face so HarfBuzz/krilla
        // positions combining marks using GPOS anchors instead of splitting base and mark.
        // Prefer the sans fallback (DejaVu Sans) when available because sans faces like
        // TeX Gyre Heros often lack GPOS mark anchors for combining diacritics.
        let has_all = |f: &LoadedFont| cluster.iter().all(|&c| f.has_char(c));
        if italic
            && let Some(fb) = self.fallback_sans_italic_font()
            && has_all(fb)
        {
            return fb;
        }
        if let Some(fb) = self.fallback_sans_font()
            && has_all(fb)
        {
            return fb;
        }
        if has_all(primary) {
            return primary;
        }
        if let Some(fb) = self.fallback_math_font()
            && has_all(fb)
        {
            return fb;
        }
        if cluster.iter().any(|c| !c.is_ascii()) {
            for fb in self.fallback_cjk_fonts() {
                if has_all(fb) {
                    return fb;
                }
            }
        }
        self.pick_face_for_char_styled(primary, cluster[0], italic)
    }

    fn split_fallback_runs<'a>(
        &'a self,
        primary: &'a LoadedFont,
        text: &str,
        italic: bool,
    ) -> Vec<(&'a LoadedFont, String)> {
        let chars: Vec<char> = text.chars().collect();
        let mut runs: Vec<(&'a LoadedFont, String)> = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let mut end = i + 1;
            while end < chars.len() && is_combining_mark(chars[end]) {
                end += 1;
            }
            let face = self.pick_face_for_cluster_styled(primary, &chars[i..end], italic);
            if let Some((last_face, last_seg)) = runs.last_mut()
                && std::ptr::eq(*last_face, face)
            {
                last_seg.extend(&chars[i..end]);
            } else {
                let seg: String = chars[i..end].iter().collect();
                runs.push((face, seg));
            }
            i = end;
        }
        runs
    }

    pub fn measure_line_width(&self, text: &str, font_size: f64, weight: FontWeight) -> f64 {
        self.measure_line_width_styled(text, font_size, weight, false)
    }

    pub fn measure_line_width_styled(
        &self,
        text: &str,
        font_size: f64,
        weight: FontWeight,
        italic: bool,
    ) -> f64 {
        let bold = weight == FontWeight::Bold;
        let primary = if italic {
            self.select_math_style(if bold {
                MathFontStyle::BoldItalic
            } else {
                MathFontStyle::Italic
            })
        } else {
            self.select(weight)
        };
        if !text.chars().any(is_combining_mark) && text.chars().all(|c| primary.has_char(c)) {
            return primary.measure_width(text, font_size, bold);
        }
        let mut total = 0.0_f64;
        for (face, seg) in self.split_fallback_runs(primary, text, italic) {
            total += face.measure_width(&seg, font_size, bold);
        }
        total
    }

    pub fn measure_runs_width(&self, runs: &[MathRun], font_size: f64, weight: FontWeight) -> f64 {
        self.measure_runs_width_styled(runs, font_size, weight, false)
    }

    pub fn measure_runs_width_styled(
        &self,
        runs: &[MathRun],
        font_size: f64,
        weight: FontWeight,
        base_italic: bool,
    ) -> f64 {
        let mut total = 0.0_f64;
        for run in runs {
            let run_fs = match run.style {
                MathRunStyle::Normal => font_size,
                MathRunStyle::Superscript | MathRunStyle::Subscript => (font_size * 0.70).max(1.0),
            };
            total += self.measure_line_width_styled(
                &run.text,
                run_fs,
                weight,
                run.effective_italic(base_italic),
            );
        }
        total
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_text_with_fallback(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    primary: &LoadedFont,
    text: &str,
    start_x: f64,
    baseline_y: f64,
    font_size: f64,
    bold: bool,
    italic: bool,
) -> f64 {
    if text.is_empty() {
        return 0.0;
    }
    if !text.chars().any(is_combining_mark) && text.chars().all(|c| primary.has_char(c)) {
        surface.draw_text(
            Point::from_xy(start_x as f32, baseline_y as f32),
            primary.font.clone(),
            font_size as f32,
            text,
            false,
            TextDirection::Auto,
        );
        return primary.measure_width(text, font_size, bold);
    }

    let mut pen_x = start_x;
    for (face, seg) in fonts.split_fallback_runs(primary, text, italic) {
        if seg.is_empty() {
            continue;
        }
        surface.draw_text(
            Point::from_xy(pen_x as f32, baseline_y as f32),
            face.font.clone(),
            font_size as f32,
            &seg,
            false,
            TextDirection::Auto,
        );
        pen_x += face.measure_width(&seg, font_size, bold);
    }
    pen_x - start_x
}

fn draw_rich_mathtext_pdf(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    layout: &plotato_style::MathLayout,
    x: f64,
    y: f64,
    align: TextAlign,
    color: Color,
    halo: Option<(Color, f64)>,
) {
    let draw_all_spans = |surface: &mut Surface<'_>| {
        for (line_idx, line) in layout.lines.iter().enumerate() {
            let base_y = y + layout.line_baselines_pt[line_idx];
            let start_x = match align {
                TextAlign::Left => x,
                TextAlign::Center => x - 0.5 * line.width_pt,
                TextAlign::Right => x - line.width_pt,
            };
            for span in &line.spans {
                if span.text.is_empty() {
                    continue;
                }
                let face = fonts.select_math_style(span.font_style);
                draw_text_with_fallback(
                    surface,
                    fonts,
                    face,
                    &span.text,
                    start_x + span.x_pt,
                    base_y + span.baseline_y_pt,
                    span.font_size_pt,
                    span.font_style.is_bold(),
                    span.font_style.is_italic(),
                );
            }
        }
    };

    if let Some((hc, hw)) = halo
        && hc.a > 0.0
        && hw.is_finite()
        && hw > 0.0
    {
        let [r8, g8, b8, _] = hc.to_rgba8();
        surface.set_fill(None);
        surface.set_stroke(Some(Stroke {
            paint: rgb::Color::new(r8, g8, b8).into(),
            width: hw as f32,
            miter_limit: 10.0,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            opacity: NormalizedF32::new(hc.a.clamp(0.0, 1.0)).unwrap_or(NormalizedF32::ONE),
            dash: None,
        }));
        draw_all_spans(surface);
    }

    if color.a <= 0.0 {
        return;
    }

    let [r8, g8, b8, _] = color.to_rgba8();
    let opacity = NormalizedF32::new(color.a.clamp(0.0, 1.0)).unwrap_or(NormalizedF32::ONE);

    surface.set_stroke(None);
    surface.set_fill(Some(Fill {
        paint: rgb::Color::new(r8, g8, b8).into(),
        opacity,
        rule: FillRule::NonZero,
    }));
    draw_all_spans(surface);

    for (line_idx, line) in layout.lines.iter().enumerate() {
        let base_y = y + layout.line_baselines_pt[line_idx];
        let start_x = match align {
            TextAlign::Left => x,
            TextAlign::Center => x - 0.5 * line.width_pt,
            TextAlign::Right => x - line.width_pt,
        };
        for prim in &line.primitives {
            match prim {
                MathPrimitive::Rule {
                    x0,
                    y: py,
                    x1,
                    thickness,
                } => {
                    let mut pb = PathBuilder::new();
                    pb.move_to((start_x + x0) as f32, (base_y + py) as f32);
                    pb.line_to((start_x + x1) as f32, (base_y + py) as f32);
                    if let Some(path) = pb.finish() {
                        surface.set_fill(None);
                        surface.set_stroke(Some(Stroke {
                            paint: rgb::Color::new(r8, g8, b8).into(),
                            width: *thickness as f32,
                            miter_limit: 10.0,
                            line_cap: LineCap::Butt,
                            line_join: LineJoin::Miter,
                            opacity,
                            dash: None,
                        }));
                        surface.draw_path(&path);
                    }
                }
                MathPrimitive::Polyline {
                    points,
                    stroke_width,
                } => {
                    if points.len() < 2 {
                        continue;
                    }
                    let mut pb = PathBuilder::new();
                    for (idx, (px, py)) in points.iter().enumerate() {
                        if idx == 0 {
                            pb.move_to((start_x + px) as f32, (base_y + py) as f32);
                        } else {
                            pb.line_to((start_x + px) as f32, (base_y + py) as f32);
                        }
                    }
                    if let Some(path) = pb.finish() {
                        surface.set_fill(None);
                        surface.set_stroke(Some(Stroke {
                            paint: rgb::Color::new(r8, g8, b8).into(),
                            width: *stroke_width as f32,
                            miter_limit: 10.0,
                            line_cap: LineCap::Round,
                            line_join: LineJoin::Round,
                            opacity,
                            dash: None,
                        }));
                        surface.draw_path(&path);
                    }
                }
                MathPrimitive::Dot { cx, cy, radius } => {
                    let x0 = (start_x + cx) as f32;
                    let y0 = (base_y + cy) as f32;
                    let r = *radius as f32;
                    let c = r * 0.55228475_f32;
                    let mut pb = PathBuilder::new();
                    pb.move_to(x0 + r, y0);
                    pb.cubic_to(x0 + r, y0 + c, x0 + c, y0 + r, x0, y0 + r);
                    pb.cubic_to(x0 - c, y0 + r, x0 - r, y0 + c, x0 - r, y0);
                    pb.cubic_to(x0 - r, y0 - c, x0 - c, y0 - r, x0, y0 - r);
                    pb.cubic_to(x0 + c, y0 - r, x0 + r, y0 - c, x0 + r, y0);
                    pb.close();
                    if let Some(path) = pb.finish() {
                        surface.set_stroke(None);
                        surface.set_fill(Some(Fill {
                            paint: rgb::Color::new(r8, g8, b8).into(),
                            opacity,
                            rule: FillRule::NonZero,
                        }));
                        surface.draw_path(&path);
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_math_runs_line(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    runs: &[MathRun],
    start_x: f64,
    baseline_y: f64,
    font_size: f64,
    weight: FontWeight,
    base_italic: bool,
) {
    let bold = weight == FontWeight::Bold;
    let mut pen_x = start_x;
    for run in runs {
        if run.text.is_empty() {
            continue;
        }
        let eff_italic = run.effective_italic(base_italic);
        let loaded = if eff_italic {
            fonts.select_math_style(if bold {
                MathFontStyle::BoldItalic
            } else {
                MathFontStyle::Italic
            })
        } else {
            fonts.select(weight)
        };
        let (run_fs, y_off) = match run.style {
            MathRunStyle::Normal => (font_size, 0.0),
            MathRunStyle::Superscript => ((font_size * 0.70).max(1.0), -0.32 * font_size),
            MathRunStyle::Subscript => ((font_size * 0.70).max(1.0), 0.24 * font_size),
        };
        pen_x += draw_text_with_fallback(
            surface,
            fonts,
            loaded,
            &run.text,
            pen_x,
            baseline_y + y_off,
            run_fs,
            bold,
            eff_italic,
        );
    }
}

/// Draw a `PositionedText` honoring the `plotato-layout` anchor contract.
pub(crate) fn draw_positioned_text(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    pt: &PositionedText,
) {
    draw_text_anchored(
        surface,
        fonts,
        &pt.text,
        pt.x,
        pt.y,
        pt.font_size,
        pt.weight,
        pt.color,
        pt.align,
        pt.rotation_deg,
    );
}

/// Draw a `PositionedText` with a stroke halo behind the glyph fill (used for inner `abc` labels).
pub(crate) fn draw_positioned_text_with_halo(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    pt: &PositionedText,
    halo_color: Color,
    halo_width: f64,
) {
    let lines = pdf_parse_lines(&pt.text);
    if lines.is_empty()
        || !pt.x.is_finite()
        || !pt.y.is_finite()
        || !pt.font_size.is_finite()
        || pt.font_size <= 0.0
        || pt.color.a <= 0.0
    {
        return;
    }

    let rotated = pt.rotation_deg.is_finite() && pt.rotation_deg.abs() > 1e-4;
    if rotated {
        surface.push_transform(&Transform::from_rotate_at(
            pt.rotation_deg as f32,
            pt.x as f32,
            pt.y as f32,
        ));
    }

    if pdf_has_rich_mathtext(&pt.text) {
        let layout = layout_mathtext_with_linespacing(
            &pt.text,
            pt.font_size,
            pt.weight == FontWeight::Bold,
            DEFAULT_LINESPACING,
            &fonts.family_spec,
        );
        draw_rich_mathtext_pdf(
            surface,
            fonts,
            &layout,
            pt.x,
            pt.y,
            pt.align,
            pt.color,
            Some((halo_color, halo_width)),
        );
        if rotated {
            surface.pop();
        }
        return;
    }

    let n_lines = lines.len().max(1);
    let line_height = pt.font_size * 1.22;
    let total_offset = (n_lines.saturating_sub(1) as f64) * 0.5 * line_height;

    let draw_lines = |surface: &mut Surface<'_>| {
        for (idx, line) in lines.iter().enumerate() {
            if line.is_empty() {
                continue;
            }
            let w = fonts.measure_runs_width(line, pt.font_size, pt.weight);
            let start_x = match pt.align {
                TextAlign::Left => pt.x,
                TextAlign::Center => pt.x - 0.5 * w,
                TextAlign::Right => pt.x - w,
            };
            let line_center_y = pt.y - total_offset + idx as f64 * line_height;
            let baseline_y = line_center_y + 0.34 * pt.font_size;
            draw_math_runs_line(
                surface,
                fonts,
                line,
                start_x,
                baseline_y,
                pt.font_size,
                pt.weight,
                false,
            );
        }
    };

    if halo_color.a > 0.0 && halo_width.is_finite() && halo_width > 0.0 {
        let [r8, g8, b8, _] = halo_color.to_rgba8();
        surface.set_fill(None);
        surface.set_stroke(Some(Stroke {
            paint: rgb::Color::new(r8, g8, b8).into(),
            width: halo_width as f32,
            miter_limit: 10.0,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            opacity: NormalizedF32::new(halo_color.a.clamp(0.0, 1.0)).unwrap_or(NormalizedF32::ONE),
            dash: None,
        }));
        draw_lines(surface);
    }

    let [r8, g8, b8, _] = pt.color.to_rgba8();
    surface.set_stroke(None);
    surface.set_fill(Some(Fill {
        paint: rgb::Color::new(r8, g8, b8).into(),
        opacity: NormalizedF32::new(pt.color.a.clamp(0.0, 1.0)).unwrap_or(NormalizedF32::ONE),
        rule: FillRule::NonZero,
    }));
    draw_lines(surface);

    if rotated {
        surface.pop();
    }
}

/// Draw text anchored at `(x, y)` where `x` respects `align` and `y` is the vertical center,
/// matching SVG `dominant-baseline="central"` via `y + 0.34 * font_size` baseline offset,
/// rotated by `rotation_deg` around `(x, y)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_text_anchored(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    text: &str,
    x: f64,
    y: f64,
    font_size: f64,
    weight: FontWeight,
    color: Color,
    align: TextAlign,
    rotation_deg: f64,
) {
    let lines = pdf_parse_lines(text);
    if lines.is_empty()
        || !x.is_finite()
        || !y.is_finite()
        || !font_size.is_finite()
        || font_size <= 0.0
        || color.a <= 0.0
    {
        return;
    }

    let [r8, g8, b8, _] = color.to_rgba8();
    let opacity = NormalizedF32::new(color.a.clamp(0.0, 1.0)).unwrap_or(NormalizedF32::ONE);

    let rotated = rotation_deg.is_finite() && rotation_deg.abs() > 1e-4;
    if rotated {
        surface.push_transform(&Transform::from_rotate_at(
            rotation_deg as f32,
            x as f32,
            y as f32,
        ));
    }

    if pdf_has_rich_mathtext(text) {
        let layout = layout_mathtext_with_linespacing(
            text,
            font_size,
            weight == FontWeight::Bold,
            DEFAULT_LINESPACING,
            &fonts.family_spec,
        );
        draw_rich_mathtext_pdf(surface, fonts, &layout, x, y, align, color, None);
        if rotated {
            surface.pop();
        }
        return;
    }

    surface.set_stroke(None);
    surface.set_fill(Some(Fill {
        paint: rgb::Color::new(r8, g8, b8).into(),
        opacity,
        rule: FillRule::NonZero,
    }));

    let n_lines = lines.len().max(1);
    let line_height = font_size * 1.22;
    let total_offset = (n_lines.saturating_sub(1) as f64) * 0.5 * line_height;

    for (idx, line) in lines.iter().enumerate() {
        if line.is_empty() {
            continue;
        }
        let w = fonts.measure_runs_width(line, font_size, weight);
        let start_x = match align {
            TextAlign::Left => x,
            TextAlign::Center => x - 0.5 * w,
            TextAlign::Right => x - w,
        };
        let line_center_y = y - total_offset + idx as f64 * line_height;
        let baseline_y = line_center_y + 0.34 * font_size;

        draw_math_runs_line(
            surface, fonts, line, start_x, baseline_y, font_size, weight, false,
        );
    }

    if rotated {
        surface.pop();
    }
}

/// Compute the PDF canvas rotation transform for a text annotation at `(x, y)`.
///
/// Uses the same sign convention as SVG `transform="rotate(deg, x, y)"`, WGPU text rendering,
/// and [`draw_text_anchored`].
pub(crate) fn annotation_rotation_transform(
    rotation_deg: f64,
    x: f64,
    y: f64,
) -> Option<Transform> {
    if rotation_deg.is_finite() && rotation_deg.abs() > 1e-4 {
        Some(Transform::from_rotate_at(
            rotation_deg as f32,
            x as f32,
            y as f32,
        ))
    } else {
        None
    }
}

/// Draw an annotation with optional bbox background/border, text halo stroke, and rotation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_annotation_styled(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    text: &str,
    x: f64,
    y: f64,
    font_size: f64,
    weight: FontWeight,
    italic: bool,
    color: Color,
    align: TextAlign,
    valign: TextVAlign,
    linespacing: Option<f64>,
    rotation_deg: f64,
    border_color: Option<Color>,
    border_width: f64,
    bbox_facecolor: Option<Color>,
    bbox_edgecolor: Option<Color>,
    bbox_pad: f64,
    bbox_radius_pt: Option<f64>,
    bbox_linewidth: Option<f64>,
    axes_linewidth: f64,
) {
    let lines = pdf_parse_lines(text);
    if lines.is_empty()
        || !x.is_finite()
        || !y.is_finite()
        || !font_size.is_finite()
        || font_size <= 0.0
    {
        return;
    }

    let n_lines = lines.len().max(1);
    let ls = linespacing
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(DEFAULT_LINESPACING);
    let line_height = font_size * ls;
    let total_offset = (n_lines.saturating_sub(1) as f64) * 0.5 * line_height;
    let cy = valign_center_y_with_linespacing(y, valign, font_size, n_lines, ls);
    let rich_layout = if pdf_has_rich_mathtext(text) {
        Some(layout_mathtext_with_linespacing_styled(
            text,
            font_size,
            weight == FontWeight::Bold,
            italic,
            ls,
            &fonts.family_spec,
        ))
    } else {
        None
    };
    let max_w = if let Some(rl) = &rich_layout {
        rl.width_pt
    } else {
        lines
            .iter()
            .map(|line| fonts.measure_runs_width_styled(line, font_size, weight, italic))
            .fold(0.0_f64, f64::max)
    };
    let total_h_box = if let Some(rl) = &rich_layout {
        rl.height_pt
    } else {
        (n_lines as f64) * line_height
    };

    let rotated = if let Some(tf) = annotation_rotation_transform(rotation_deg, x, y) {
        surface.push_transform(&tf);
        true
    } else {
        false
    };

    // Optional bounding box around annotation text
    if bbox_facecolor.is_some() || bbox_edgecolor.is_some() {
        let pad = if bbox_pad.is_finite() && bbox_pad >= 0.0 {
            bbox_pad
        } else {
            0.0
        };
        let total_h = total_h_box;
        let bx = match align {
            TextAlign::Left => x,
            TextAlign::Center => x - 0.5 * max_w,
            TextAlign::Right => x - max_w,
        } - pad;
        let by = cy - 0.5 * total_h - pad;
        let bw = (max_w + 2.0 * pad).max(0.0);
        let bh = (total_h + 2.0 * pad).max(0.0);
        if let Some(kr) = KRect::from_xywh(bx as f32, by as f32, bw as f32, bh as f32) {
            let mut pb = PathBuilder::new();
            let rad = bbox_radius_pt
                .filter(|v| v.is_finite() && *v > 0.0)
                .map(|v| v.min(0.5 * bw.min(bh)))
                .unwrap_or(0.0);
            if rad > 0.0 {
                let x0 = bx as f32;
                let y0 = by as f32;
                let x1 = (bx + bw) as f32;
                let y1 = (by + bh) as f32;
                let r = rad as f32;
                let c = r * 0.55228475_f32;
                pb.move_to(x0 + r, y0);
                pb.line_to(x1 - r, y0);
                pb.cubic_to(x1 - r + c, y0, x1, y0 + r - c, x1, y0 + r);
                pb.line_to(x1, y1 - r);
                pb.cubic_to(x1, y1 - r + c, x1 - r + c, y1, x1 - r, y1);
                pb.line_to(x0 + r, y1);
                pb.cubic_to(x0 + r - c, y1, x0, y1 - r + c, x0, y1 - r);
                pb.line_to(x0, y0 + r);
                pb.cubic_to(x0, y0 + r - c, x0 + r - c, y0, x0 + r, y0);
                pb.close();
            } else {
                pb.push_rect(kr);
            }
            if let Some(path) = pb.finish() {
                let fill = bbox_facecolor.filter(|c| c.a > 0.0).map(|c| {
                    let [r8, g8, b8, _] = c.to_rgba8();
                    Fill {
                        paint: rgb::Color::new(r8, g8, b8).into(),
                        opacity: NormalizedF32::new(c.a.clamp(0.0, 1.0))
                            .unwrap_or(NormalizedF32::ONE),
                        rule: FillRule::NonZero,
                    }
                });
                let eff_bbox_lw = bbox_linewidth
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .unwrap_or_else(|| axes_linewidth.max(0.6));
                let stroke = if eff_bbox_lw > 0.0 {
                    bbox_edgecolor.filter(|c| c.a > 0.0).map(|c| {
                        let [r8, g8, b8, _] = c.to_rgba8();
                        Stroke {
                            paint: rgb::Color::new(r8, g8, b8).into(),
                            width: eff_bbox_lw as f32,
                            miter_limit: 10.0,
                            line_cap: LineCap::Square,
                            line_join: LineJoin::Miter,
                            opacity: NormalizedF32::new(c.a.clamp(0.0, 1.0))
                                .unwrap_or(NormalizedF32::ONE),
                            dash: None,
                        }
                    })
                } else {
                    None
                };
                if fill.is_some() || stroke.is_some() {
                    surface.set_fill(fill);
                    surface.set_stroke(stroke);
                    surface.draw_path(&path);
                }
            }
        }
    }

    if let Some(rl) = &rich_layout {
        let halo = border_color.map(|bc| (bc, border_width));
        draw_rich_mathtext_pdf(surface, fonts, rl, x, cy, align, color, halo);
        if rotated {
            surface.pop();
        }
        return;
    }

    let draw_lines = |surface: &mut Surface<'_>| {
        for (idx, line) in lines.iter().enumerate() {
            if line.is_empty() {
                continue;
            }
            let w = fonts.measure_runs_width_styled(line, font_size, weight, italic);
            let start_x = match align {
                TextAlign::Left => x,
                TextAlign::Center => x - 0.5 * w,
                TextAlign::Right => x - w,
            };
            let line_center_y = cy - total_offset + idx as f64 * line_height;
            let baseline_y = line_center_y + 0.34 * font_size;
            draw_math_runs_line(
                surface, fonts, line, start_x, baseline_y, font_size, weight, italic,
            );
        }
    };

    // Optional text border / halo stroke behind text fill
    if let Some(bc) = border_color
        && bc.a > 0.0
        && border_width.is_finite()
        && border_width > 0.0
    {
        let [r8, g8, b8, _] = bc.to_rgba8();
        surface.set_fill(None);
        surface.set_stroke(Some(Stroke {
            paint: rgb::Color::new(r8, g8, b8).into(),
            width: border_width as f32,
            miter_limit: 10.0,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            opacity: NormalizedF32::new(bc.a.clamp(0.0, 1.0)).unwrap_or(NormalizedF32::ONE),
            dash: None,
        }));
        draw_lines(surface);
    }

    if color.a > 0.0 {
        let [r8, g8, b8, _] = color.to_rgba8();
        surface.set_stroke(None);
        surface.set_fill(Some(Fill {
            paint: rgb::Color::new(r8, g8, b8).into(),
            opacity: NormalizedF32::new(color.a.clamp(0.0, 1.0)).unwrap_or(NormalizedF32::ONE),
            rule: FillRule::NonZero,
        }));
        draw_lines(surface);
    }

    if rotated {
        surface.pop();
    }
}

/// Lightweight OpenType `head` + `hhea` + `hmtx` + `cmap` parser for exact advance widths.
struct OpenTypeAdvance {
    units_per_em: f64,
    advances: Vec<u16>,
    cmap: HashMap<u32, u16>,
}

impl OpenTypeAdvance {
    fn parse(data: &[u8], face_index: u32) -> Option<Self> {
        let sfnt_offset = if data.get(0..4) == Some(b"ttcf") {
            let num_fonts = read_u32(data, 8)?;
            if face_index >= num_fonts {
                return None;
            }
            read_u32(data, 12 + (face_index as usize) * 4)? as usize
        } else {
            0
        };

        let num_tables = read_u16(data, sfnt_offset + 4)? as usize;
        let mut head_off = None;
        let mut hhea_off = None;
        let mut hmtx_off = None;
        let mut cmap_off = None;

        for i in 0..num_tables {
            let rec = sfnt_offset + 12 + i * 16;
            let tag = data.get(rec..rec + 4)?;
            let off = read_u32(data, rec + 8)? as usize;
            match tag {
                b"head" => head_off = Some(off),
                b"hhea" => hhea_off = Some(off),
                b"hmtx" => hmtx_off = Some(off),
                b"cmap" => cmap_off = Some(off),
                _ => {}
            }
        }

        let units_per_em = read_u16(data, head_off? + 18)? as f64;
        if units_per_em <= 0.0 {
            return None;
        }
        let num_hmetrics = read_u16(data, hhea_off? + 34)? as usize;
        if num_hmetrics == 0 {
            return None;
        }
        let hmtx = hmtx_off?;
        let mut advances = Vec::with_capacity(num_hmetrics);
        for i in 0..num_hmetrics {
            advances.push(read_u16(data, hmtx + i * 4)?);
        }

        let cmap = parse_cmap(data, cmap_off?)?;
        Some(Self {
            units_per_em,
            advances,
            cmap,
        })
    }

    fn measure_width(&self, text: &str, font_size: f64) -> f64 {
        let last_adv = *self.advances.last().unwrap_or(&0);
        let mut total_units = 0_u64;
        for ch in text.chars() {
            let gid = self.cmap.get(&(ch as u32)).copied().unwrap_or(0) as usize;
            let adv = self.advances.get(gid).copied().unwrap_or(last_adv);
            total_units += adv as u64;
        }
        (total_units as f64 / self.units_per_em) * font_size
    }
}

fn parse_cmap(data: &[u8], cmap_off: usize) -> Option<HashMap<u32, u16>> {
    let num_subtables = read_u16(data, cmap_off + 2)? as usize;
    let mut best_f12: Option<usize> = None;
    let mut best_f4: Option<usize> = None;

    for i in 0..num_subtables {
        let rec = cmap_off + 4 + i * 8;
        let platform = read_u16(data, rec)?;
        let encoding = read_u16(data, rec + 2)?;
        let sub_off = cmap_off + read_u32(data, rec + 4)? as usize;
        let format = read_u16(data, sub_off)?;
        let is_unicode = platform == 0 || (platform == 3 && (encoding == 1 || encoding == 10));
        if !is_unicode {
            continue;
        }
        if format == 12 && best_f12.is_none() {
            best_f12 = Some(sub_off);
        } else if format == 4 && best_f4.is_none() {
            best_f4 = Some(sub_off);
        }
    }

    if let Some(sub) = best_f12 {
        return parse_cmap_format12(data, sub);
    }
    if let Some(sub) = best_f4 {
        return parse_cmap_format4(data, sub);
    }
    None
}

fn parse_cmap_format12(data: &[u8], sub: usize) -> Option<HashMap<u32, u16>> {
    let num_groups = read_u32(data, sub + 12)? as usize;
    let mut map = HashMap::new();
    for g in 0..num_groups {
        let off = sub + 16 + g * 12;
        let start = read_u32(data, off)?;
        let end = read_u32(data, off + 4)?;
        let start_gid = read_u32(data, off + 8)?;
        if end < start {
            continue;
        }
        // Guard against malformed huge ranges.
        let count = end - start;
        if count > 65536 {
            continue;
        }
        for k in 0..=count {
            map.insert(start + k, (start_gid + k) as u16);
        }
    }
    Some(map)
}

fn parse_cmap_format4(data: &[u8], sub: usize) -> Option<HashMap<u32, u16>> {
    let seg_count_x2 = read_u16(data, sub + 6)? as usize;
    let seg_count = seg_count_x2 / 2;
    let end_codes_off = sub + 14;
    let start_codes_off = end_codes_off + seg_count_x2 + 2;
    let id_delta_off = start_codes_off + seg_count_x2;
    let id_range_off = id_delta_off + seg_count_x2;

    let mut map = HashMap::new();
    for i in 0..seg_count {
        let end_code = read_u16(data, end_codes_off + i * 2)?;
        let start_code = read_u16(data, start_codes_off + i * 2)?;
        if start_code == 0xFFFF && end_code == 0xFFFF {
            break;
        }
        let id_delta = read_u16(data, id_delta_off + i * 2)? as i16;
        let range_offset_pos = id_range_off + i * 2;
        let range_offset = read_u16(data, range_offset_pos)?;

        for code in start_code..=end_code {
            let gid = if range_offset == 0 {
                (code as i32 + id_delta as i32) as u16
            } else {
                let glyph_idx_off =
                    range_offset_pos + range_offset as usize + (code - start_code) as usize * 2;
                let g = read_u16(data, glyph_idx_off)?;
                if g == 0 {
                    0
                } else {
                    (g as i32 + id_delta as i32) as u16
                }
            };
            if gid != 0 {
                map.insert(code as u32, gid);
            }
        }
    }
    Some(map)
}

#[inline]
fn read_u16(data: &[u8], offset: usize) -> Option<u16> {
    let bytes = data.get(offset..offset + 2)?;
    Some(u16::from_be_bytes([bytes[0], bytes[1]]))
}

#[inline]
fn read_u32(data: &[u8], offset: usize) -> Option<u32> {
    let bytes = data.get(offset..offset + 4)?;
    Some(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::Mutex;

    static PDF_FONT_TEST_MUTEX: Mutex<()> = Mutex::new(());

    struct PdfFontRegistryGuard;

    impl Drop for PdfFontRegistryGuard {
        fn drop(&mut self) {
            plotato_style::clear_registered_fonts();
        }
    }

    fn find_system_ttf() -> Option<PathBuf> {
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
        candidates.iter().map(PathBuf::from).find(|p| p.is_file())
    }

    #[test]
    fn pdf_font_loader_handles_runtime_registration_and_generation_invalidation() {
        let _lock = PDF_FONT_TEST_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        plotato_style::clear_registered_fonts();
        let _guard = PdfFontRegistryGuard;

        // Invalid path fails; empty bytes are ignored; unparseable bytes fall back to system fonts.
        assert!(plotato_style::register_font_file("/nonexistent/pdf_font.ttf").is_err());
        assert_eq!(
            plotato_style::register_font_bytes("EmptyPdf", Vec::new()),
            0
        );
        assert_eq!(
            plotato_style::register_font_bytes("CorruptPdfFont", b"not-a-valid-font".to_vec()),
            1
        );
        if !system_font_db().is_empty() {
            let fallback = load_default_fonts().unwrap();
            assert!(fallback.measure_line_width("Test", 10.0, FontWeight::Normal) > 0.0);
        }

        plotato_style::clear_registered_fonts();

        if let Some(sys_ttf) = find_system_ttf() {
            // Register via file and verify cache + generation invalidation.
            let gen_before = plotato_style::font_registry_generation();
            assert_eq!(plotato_style::register_font_file(&sys_ttf).unwrap(), 1);
            assert!(plotato_style::font_registry_generation() > gen_before);

            let pack_file = load_default_fonts().expect("registered font file should load");
            let pack_file_cached = load_default_fonts().expect("cached pack should load");
            assert!(std::ptr::eq(pack_file, pack_file_cached));
            assert!(pack_file.measure_line_width("Plotato", 12.0, FontWeight::Normal) > 0.0);

            // Register via directory scan in an isolated temp dir.
            let temp_dir =
                std::env::temp_dir().join(format!("plotato_pdf_font_dir_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&temp_dir);
            std::fs::create_dir_all(&temp_dir).unwrap();
            let raw_bytes = std::fs::read(&sys_ttf).unwrap();
            std::fs::write(temp_dir.join("registered.ttf"), &raw_bytes).unwrap();

            plotato_style::clear_registered_fonts();
            assert_eq!(plotato_style::register_font_dir(&temp_dir).unwrap(), 1);
            let pack_dir = load_default_fonts().expect("dir-registered font should load");
            assert!(!std::ptr::eq(pack_file, pack_dir));
            let _ = std::fs::remove_dir_all(&temp_dir);

            // Register via raw bytes and verify cache invalidation + loading.
            plotato_style::clear_registered_fonts();
            assert_eq!(
                plotato_style::register_font_bytes("PlotatoCustomPdfSans", raw_bytes),
                1
            );
            let pack_bytes = load_default_fonts().expect("registered bytes should load");
            assert!(!std::ptr::eq(pack_dir, pack_bytes));
            assert!(pack_bytes.measure_line_width("Vector PDF", 10.0, FontWeight::Normal) > 0.0);

            // End-to-end PDF export succeeds with registered custom font active.
            let mut fig = plotato_core::FigureSpec::subplots(1, 1).with_suptitle("Custom Font PDF");
            fig.add_line(0, vec![0.0, 1.0, 2.0], vec![0.5, 1.5, 1.0], Some("S"))
                .unwrap();
            let pdf = crate::render_pdf(&fig).expect("PDF render with registered font");
            assert!(pdf.starts_with(b"%PDF-"));
        }
    }

    #[test]
    fn pdf_renders_rich_mathtext_end_to_end() {
        let mut fig = plotato_core::FigureSpec::subplots(1, 1).with_suptitle(
            r"$\mathbb{E}[\sqrt[3]{x^2+y^2}] = \begin{pmatrix} a & b \\ c & d \end{pmatrix}$",
        );
        fig.add_line(
            0,
            vec![0.0, 1.0, 2.0],
            vec![0.2, 1.4, 0.8],
            Some(r"$\mathbf{F} + \mathit{v} + \mathtt{id} + \mathcal{L} + \overline{x} + \underline{y}$"),
        )
        .unwrap();
        fig.axes[0].config.xlabel =
            Some(r"$\left(\frac{\hat{x} + \vec{v}}{\sqrt{2\pi}}\right) + \widehat{AB}$".into());
        fig.add_legend(
            plotato_core::GuideTarget::Axes(0),
            plotato_core::LegendLocation::UpperRight,
            None,
            None,
        );
        let pdf = crate::render_pdf(&fig).expect("rich mathtext PDF render");
        assert!(pdf.starts_with(b"%PDF-"));
        assert!(pdf.len() > 2000);
    }

    #[test]
    fn pdf_groups_combining_clusters_and_renders_uppercase_hat_d() {
        let pack = load_default_fonts().expect("default font pack");
        let primary = pack.select_math_style(MathFontStyle::Italic);
        let runs = pack.split_fallback_runs(primary, "A D\u{0302} B", true);
        // Base 'D' and combining circumflex U+0302 must never be split across separate font runs
        assert!(
            runs.iter().any(|(_, seg)| seg.contains("D\u{0302}")),
            "base+combining cluster 'D\\u{{0302}}' was split across fallback runs: {:?}",
            runs.iter().map(|(_, s)| s.as_str()).collect::<Vec<_>>()
        );

        let mut fig = plotato_core::FigureSpec::subplots(1, 1).with_suptitle(
            r"$\Delta \ln \hat{D}$ and $V_{\mathrm{tip}}, V_{\mathrm{min}}, V_{\mathrm{eff}}$",
        );
        fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some(r"$\hat{D}$"))
            .unwrap();
        fig.axes[0].config.ylabel = Some(r"$\Delta \ln \hat{D}$".into());
        let pdf = crate::render_pdf(&fig).expect("uppercase hat PDF render");
        assert!(pdf.starts_with(b"%PDF-"));
        assert!(pdf.len() > 1500);
    }
}
