use std::path::Path;
use std::sync::{Arc, OnceLock, RwLock};

use resvg::usvg;

/// Standard sans-serif font groups checked directly on disk before scanning the full OS font tree.
///
/// Loading a handful of known sans-serif font files directly avoids walking hundreds of
/// unrelated system fonts (e.g. `/usr/share/fonts/noto` with 1,000+ faces) on cold startup.
pub(crate) const FAST_FONT_GROUPS: &[&[&str]] = &[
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

const DEFAULT_SANS_NAMES: &[&str] = &[
    "tex gyre heros",
    "dejavu sans",
    "helvetica",
    "arial",
    "liberation sans",
    "noto sans",
    "sans-serif",
];

pub(super) struct CachedFontDb {
    pub(super) db: Arc<usvg::fontdb::Database>,
    pub(super) default_family: String,
}

type CustomFontDbCache = RwLock<Option<(u64, Arc<CachedFontDb>)>>;

const FAST_EXTRA_MATH_MONO_PATHS: &[&str] = &[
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
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/noto/NotoSansMono-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
];

static FAST_FONT_DB: OnceLock<Arc<CachedFontDb>> = OnceLock::new();
pub(super) static FAST_MATH_FONT_DB: OnceLock<Arc<CachedFontDb>> = OnceLock::new();
static FULL_FONT_DB: OnceLock<Arc<CachedFontDb>> = OnceLock::new();
static CUSTOM_FAST_FONT_DB: OnceLock<CustomFontDbCache> = OnceLock::new();
static CUSTOM_FULL_FONT_DB: OnceLock<CustomFontDbCache> = OnceLock::new();

fn load_registered_fonts_into_db(db: &mut usvg::fontdb::Database) -> usize {
    let mut loaded = 0usize;
    for path in plotato_style::registered_font_paths() {
        if db.load_font_file(&path).is_ok() {
            loaded += 1;
        }
    }
    for (_name, bytes) in plotato_style::registered_font_bytes() {
        let before = db.len();
        db.load_font_source(usvg::fontdb::Source::Binary(bytes));
        if db.len() > before {
            loaded += 1;
        }
    }
    loaded
}

fn load_fast_system_groups(db: &mut usvg::fontdb::Database) {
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
            // Load at most two families (primary sans + secondary Unicode fallback) for fast init.
            if loaded_groups >= 2 {
                break;
            }
        }
    }

    if db.is_empty() {
        db.load_system_fonts();
    }
}

fn build_fast_font_db() -> Arc<CachedFontDb> {
    let mut db = usvg::fontdb::Database::new();
    load_fast_system_groups(&mut db);

    let default_family = pick_default_family(&db);
    db.set_sans_serif_family(default_family.clone());
    db.set_serif_family(default_family.clone());
    db.set_monospace_family(default_family.clone());

    Arc::new(CachedFontDb {
        db: Arc::new(db),
        default_family,
    })
}

pub(super) fn build_fast_math_font_db() -> Arc<CachedFontDb> {
    let mut db = usvg::fontdb::Database::new();
    load_fast_system_groups(&mut db);
    for &path_str in FAST_EXTRA_MATH_MONO_PATHS {
        let path = Path::new(path_str);
        if path.is_file() {
            let _ = db.load_font_file(path);
        }
    }
    let default_family = pick_default_family(&db);
    db.set_sans_serif_family(default_family.clone());
    db.set_serif_family(default_family.clone());
    db.set_monospace_family("DejaVu Sans Mono".to_string());
    Arc::new(CachedFontDb {
        db: Arc::new(db),
        default_family,
    })
}

fn build_full_font_db() -> Arc<CachedFontDb> {
    let mut db = usvg::fontdb::Database::new();
    db.load_system_fonts();
    let default_family = pick_default_family(&db);
    if !default_family.is_empty() {
        db.set_sans_serif_family(default_family.clone());
    }
    Arc::new(CachedFontDb {
        db: Arc::new(db),
        default_family,
    })
}

fn get_or_build_custom_fast_db(generation: u64) -> Arc<CachedFontDb> {
    let lock = CUSTOM_FAST_FONT_DB.get_or_init(|| RwLock::new(None));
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

    let mut db = usvg::fontdb::Database::new();
    let user_loaded = load_registered_fonts_into_db(&mut db);
    let built = if user_loaded == 0 {
        Arc::clone(FAST_FONT_DB.get_or_init(build_fast_font_db))
    } else {
        load_fast_system_groups(&mut db);
        let default_family = pick_default_family(&db);
        db.set_sans_serif_family(default_family.clone());
        db.set_serif_family(default_family.clone());
        db.set_monospace_family(default_family.clone());
        Arc::new(CachedFontDb {
            db: Arc::new(db),
            default_family,
        })
    };

    *guard = Some((generation, Arc::clone(&built)));
    built
}

fn get_or_build_custom_full_db(generation: u64) -> Arc<CachedFontDb> {
    let lock = CUSTOM_FULL_FONT_DB.get_or_init(|| RwLock::new(None));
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

    let mut db = usvg::fontdb::Database::new();
    let user_loaded = load_registered_fonts_into_db(&mut db);
    let built = if user_loaded == 0 {
        Arc::clone(FULL_FONT_DB.get_or_init(build_full_font_db))
    } else {
        db.load_system_fonts();
        let default_family = pick_default_family(&db);
        if !default_family.is_empty() {
            db.set_sans_serif_family(default_family.clone());
        }
        Arc::new(CachedFontDb {
            db: Arc::new(db),
            default_family,
        })
    };

    *guard = Some((generation, Arc::clone(&built)));
    built
}

fn pick_default_family(db: &usvg::fontdb::Database) -> String {
    for candidate in [
        "TeX Gyre Heros",
        "DejaVu Sans",
        "Liberation Sans",
        "Helvetica",
        "Arial",
        "Noto Sans",
    ] {
        let query = usvg::fontdb::Query {
            families: &[usvg::fontdb::Family::Name(candidate)],
            weight: usvg::fontdb::Weight::NORMAL,
            stretch: usvg::fontdb::Stretch::Normal,
            style: usvg::fontdb::Style::Normal,
        };
        if db.query(&query).is_some() {
            return candidate.to_string();
        }
    }
    db.faces()
        .next()
        .and_then(|f| f.families.first().map(|(name, _)| name.clone()))
        .unwrap_or_else(|| "sans-serif".to_string())
}

pub(super) fn is_all_default_sans(requested_families: &[String]) -> bool {
    requested_families.iter().all(|f| {
        let t = f.trim();
        t.is_empty()
            || DEFAULT_SANS_NAMES
                .iter()
                .any(|&name| t.eq_ignore_ascii_case(name))
    })
}

pub(super) fn select_full_font_db() -> Arc<CachedFontDb> {
    let generation = plotato_style::font_registry_generation();
    if generation == 0 {
        Arc::clone(FULL_FONT_DB.get_or_init(build_full_font_db))
    } else {
        get_or_build_custom_full_db(generation)
    }
}

pub(super) fn select_font_db(requested_families: &[String]) -> Arc<CachedFontDb> {
    let generation = plotato_style::font_registry_generation();
    if generation == 0 {
        let fast = FAST_FONT_DB.get_or_init(build_fast_font_db);

        if requested_families.is_empty() || is_all_default_sans(requested_families) {
            return Arc::clone(fast);
        }

        // Only stay on fast DB when the primary requested family is actually loaded in fast DB
        // (so stacks like "Arial, DejaVu Sans Mono" or "TeX Gyre Heros, DejaVu Sans Mono"
        // when the first font is absent load the full DB to resolve the backup family).
        let first = requested_families[0].trim();
        let query = usvg::fontdb::Query {
            families: &[usvg::fontdb::Family::Name(first)],
            weight: usvg::fontdb::Weight::NORMAL,
            stretch: usvg::fontdb::Stretch::Normal,
            style: usvg::fontdb::Style::Normal,
        };
        if !first.is_empty() && fast.db.query(&query).is_some() {
            return Arc::clone(fast);
        }

        return Arc::clone(FULL_FONT_DB.get_or_init(build_full_font_db));
    }

    let custom_fast = get_or_build_custom_fast_db(generation);
    if requested_families.is_empty() || is_all_default_sans(requested_families) {
        return custom_fast;
    }

    let first = requested_families[0].trim();
    let query = usvg::fontdb::Query {
        families: &[usvg::fontdb::Family::Name(first)],
        weight: usvg::fontdb::Weight::NORMAL,
        stretch: usvg::fontdb::Stretch::Normal,
        style: usvg::fontdb::Style::Normal,
    };
    if !first.is_empty() && custom_fast.db.query(&query).is_some() {
        return custom_fast;
    }

    get_or_build_custom_full_db(generation)
}
