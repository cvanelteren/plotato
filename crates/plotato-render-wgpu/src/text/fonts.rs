//! Font pack loading, caching, glyph cache, and styled text width measurement.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use fontdue::{Font, FontSettings, Metrics};
use plotato_style::font_metrics::{
    FAST_MATH_FONT_PATHS, fast_system_font_db, is_default_sans_stack,
    load_best_font_with_user_priority, load_best_normal_font_with, load_fallback_cjk_with,
    load_fallback_math_with, load_fallback_sans_italic_with, load_fallback_sans_with,
    load_family_spec_ordered_with, load_mono_face_with, load_styled_face_with, registered_font_db,
    system_font_db,
};
use plotato_style::{FontWeight, MathFontStyle, MathRun, MathRunStyle, is_combining_mark};

pub(crate) struct FontPack {
    pub(super) regular: Font,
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
        load_styled_face_with(
            &self.family_spec,
            self.fallback_user_db.as_deref(),
            true,
            weight,
            style,
            try_load_font,
        )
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
                    .get_or_init(|| load_mono_face_with(try_load_font))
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
                load_fallback_sans_with(self.fallback_user_db.as_deref(), true, try_load_font)
            })
            .as_ref()
    }

    fn fallback_math_font(&self) -> Option<&Font> {
        self.fallback_math
            .get_or_init(|| {
                for &path_str in FAST_MATH_FONT_PATHS {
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
                load_fallback_math_with(try_load_font)
            })
            .as_ref()
    }

    fn fallback_italic_font(&self) -> Option<&Font> {
        self.fallback_italic
            .get_or_init(|| load_fallback_sans_italic_with(true, try_load_font))
            .as_ref()
    }

    fn fallback_cjk_fonts(&self) -> &[Font] {
        self.fallback_cjk
            .get_or_init(|| load_fallback_cjk_with(self.fallback_user_db.as_deref(), try_load_font))
    }

    pub(super) fn font_for_char_styled(&self, style: MathFontStyle, ch: char) -> (u8, &Font) {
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

static DEFAULT_FONT_PACK: OnceLock<Option<Arc<FontPack>>> = OnceLock::new();
static CUSTOM_FONT_PACK: OnceLock<CustomFontPackCache> = OnceLock::new();
static FAMILY_FONT_PACK: OnceLock<FamilyFontPackCache> = OnceLock::new();

fn default_font_pack() -> Option<Arc<FontPack>> {
    DEFAULT_FONT_PACK
        .get_or_init(|| {
            let fast_db = fast_system_font_db();
            let db = if !fast_db.is_empty() {
                fast_db
            } else {
                system_font_db()
            };
            let regular = load_best_normal_font_with(db, fontdb::Weight::NORMAL, try_load_font)?;
            let bold = load_best_normal_font_with(db, fontdb::Weight::BOLD, try_load_font)
                .unwrap_or_else(|| regular.clone());
            Some(Arc::new(FontPack::new(regular, bold, String::new(), None)))
        })
        .clone()
}

pub(super) fn load_fonts() -> Option<Arc<FontPack>> {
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
        let regular = load_best_font_with_user_priority(
            &user_db,
            sys_db,
            fontdb::Weight::NORMAL,
            try_load_font,
        )?;
        let bold = load_best_font_with_user_priority(
            &user_db,
            sys_db,
            fontdb::Weight::BOLD,
            try_load_font,
        )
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

pub(super) fn load_fonts_for_family(family_spec: &str) -> Option<Arc<FontPack>> {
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
    let built = if let Some(regular) = load_family_spec_ordered_with(
        user_db,
        Some(fast_db),
        trimmed,
        fontdb::Weight::NORMAL,
        fontdb::Style::Normal,
        try_load_font,
    ) {
        let bold = load_family_spec_ordered_with(
            user_db,
            Some(fast_db),
            trimmed,
            fontdb::Weight::BOLD,
            fontdb::Style::Normal,
            try_load_font,
        )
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

pub(super) fn try_load_font(db: &fontdb::Database, id: fontdb::ID) -> Option<Font> {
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

pub(super) type GlyphKey = (u8, char, u32);
pub(super) type GlyphEntry = (Metrics, Vec<u8>);
pub(super) type GlyphCacheState = ((u64, String), HashMap<GlyphKey, GlyphEntry>);

pub(super) const MAX_GLYPH_CACHE_ENTRIES: usize = 4096;
static GLOBAL_GLYPH_CACHE: OnceLock<Mutex<GlyphCacheState>> = OnceLock::new();

pub(super) fn global_glyph_cache() -> &'static Mutex<GlyphCacheState> {
    GLOBAL_GLYPH_CACHE.get_or_init(|| Mutex::new(((0, String::new()), HashMap::with_capacity(512))))
}

pub(super) fn measure_line_width_px_styled(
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

pub(super) fn measure_runs_width_px_styled(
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
