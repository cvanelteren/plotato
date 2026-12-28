//! Shared `fontdb` database caches, CSS family resolution, styled face lookup,
//! and CJK fallback discovery used by `plotato-style`, `plotato-export-pdf`, and `plotato-render-wgpu`.

use std::path::Path;
use std::sync::{Arc, OnceLock, RwLock};

pub use super::candidates::{
    FALLBACK_CJK_CANDIDATES, FALLBACK_MATH_CANDIDATES, FALLBACK_SANS_CANDIDATES, FAST_FONT_GROUPS,
    FAST_MATH_FONT_PATHS, MONO_CANDIDATES, SANS_CANDIDATES, SERIF_CANDIDATES, is_cjk_family_name,
    is_default_sans_stack, is_default_sans_token,
};

type RegisteredFontDbCache = RwLock<Option<(u64, Arc<fontdb::Database>)>>;

static FAST_SYS_DB: OnceLock<fontdb::Database> = OnceLock::new();
static FULL_SYS_DB: OnceLock<fontdb::Database> = OnceLock::new();
static REGISTERED_DB: OnceLock<RegisteredFontDbCache> = OnceLock::new();

/// Shared fast on-disk font database containing up to two default sans-serif groups (`< 1 ms`).
pub fn fast_system_font_db() -> &'static fontdb::Database {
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
                if loaded_groups >= 2 {
                    break;
                }
            }
        }
        db
    })
}

/// Shared lazily-loaded full system font database.
pub fn system_font_db() -> &'static fontdb::Database {
    FULL_SYS_DB.get_or_init(|| {
        let mut db = fontdb::Database::new();
        db.load_system_fonts();
        db
    })
}

/// Shared cached font database for runtime-registered custom fonts at `generation`.
pub fn registered_font_db(generation: u64) -> Arc<fontdb::Database> {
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

/// Query `family` in `db` with `(weight, style)` (falling back to `Oblique` for `Italic` and
/// then case-insensitive family matching), loading the matched face via `load`.
pub fn query_family_with<T>(
    db: &fontdb::Database,
    family: &str,
    weight: fontdb::Weight,
    style: fontdb::Style,
    mut load: impl FnMut(&fontdb::Database, fontdb::ID) -> Option<T>,
) -> Option<T> {
    let query = fontdb::Query {
        families: &[fontdb::Family::Name(family)],
        weight,
        stretch: fontdb::Stretch::Normal,
        style,
    };
    if let Some(id) = db.query(&query)
        && let Some(loaded) = load(db, id)
    {
        return Some(loaded);
    }

    if style == fontdb::Style::Italic {
        let q_oblique = fontdb::Query {
            families: &[fontdb::Family::Name(family)],
            weight,
            stretch: fontdb::Stretch::Normal,
            style: fontdb::Style::Oblique,
        };
        if let Some(id) = db.query(&q_oblique)
            && let Some(loaded) = load(db, id)
        {
            return Some(loaded);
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
        if style_ok
            && face.weight == weight
            && let Some(loaded) = load(db, face.id)
        {
            return Some(loaded);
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
            && let Some(loaded) = load(db, id)
        {
            return Some(loaded);
        }
    }
    None
}

/// Load the best default sans-serif normal-style face from `db` matching `weight`.
pub fn load_best_normal_font_with<T>(
    db: &fontdb::Database,
    weight: fontdb::Weight,
    mut load: impl FnMut(&fontdb::Database, fontdb::ID) -> Option<T>,
) -> Option<T> {
    for &family in SANS_CANDIDATES {
        let query = fontdb::Query {
            families: &[fontdb::Family::Name(family)],
            weight,
            stretch: fontdb::Stretch::Normal,
            style: fontdb::Style::Normal,
        };
        if let Some(id) = db.query(&query)
            && let Some(loaded) = load(db, id)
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
        && let Some(loaded) = load(db, id)
    {
        return Some(loaded);
    }

    let mut fallback_normal: Option<fontdb::ID> = None;
    for face in db.faces() {
        if face.style == fontdb::Style::Normal
            && face.weight == weight
            && let Some(loaded) = load(db, face.id)
        {
            return Some(loaded);
        }
        if fallback_normal.is_none() && face.style == fontdb::Style::Normal {
            fallback_normal = Some(face.id);
        }
    }
    if let Some(id) = fallback_normal
        && let Some(loaded) = load(db, id)
    {
        return Some(loaded);
    }
    for face in db.faces() {
        if let Some(loaded) = load(db, face.id) {
            return Some(loaded);
        }
    }
    None
}

/// Load the best default sans-serif face from `db` for `(weight, style)`.
pub fn load_best_sans_with<T>(
    db: &fontdb::Database,
    weight: fontdb::Weight,
    style: fontdb::Style,
    mut load: impl FnMut(&fontdb::Database, fontdb::ID) -> Option<T>,
) -> Option<T> {
    for &family in SANS_CANDIDATES {
        if let Some(loaded) = query_family_with(db, family, weight, style, &mut load) {
            return Some(loaded);
        }
    }
    let q = fontdb::Query {
        families: &[fontdb::Family::SansSerif],
        weight,
        stretch: fontdb::Stretch::Normal,
        style,
    };
    if let Some(id) = db.query(&q)
        && let Some(loaded) = load(db, id)
    {
        return Some(loaded);
    }
    for face in db.faces() {
        if let Some(loaded) = load(db, face.id) {
            return Some(loaded);
        }
    }
    None
}

/// Load the best default sans-serif face checking `user_db` ahead of `sys_db` in candidate order.
pub fn load_best_font_with_user_priority<T>(
    user_db: &fontdb::Database,
    sys_db: &fontdb::Database,
    weight: fontdb::Weight,
    mut load: impl FnMut(&fontdb::Database, fontdb::ID) -> Option<T>,
) -> Option<T> {
    for &family in SANS_CANDIDATES {
        if let Some(loaded) =
            query_family_with(user_db, family, weight, fontdb::Style::Normal, &mut load)
        {
            return Some(loaded);
        }
        let query = fontdb::Query {
            families: &[fontdb::Family::Name(family)],
            weight,
            stretch: fontdb::Stretch::Normal,
            style: fontdb::Style::Normal,
        };
        if let Some(id) = sys_db.query(&query)
            && let Some(loaded) = load(sys_db, id)
        {
            return Some(loaded);
        }
    }
    if let Some(loaded) = load_best_normal_font_with(user_db, weight, &mut load) {
        return Some(loaded);
    }
    load_best_normal_font_with(sys_db, weight, load)
}

/// Resolve a single CSS font-family token (`"serif"`, `"sans-serif"`, `"monospace"`, or a family
/// name) inside `db`.
pub fn load_single_token_with<T>(
    db: &fontdb::Database,
    tok: &str,
    weight: fontdb::Weight,
    style: fontdb::Style,
    mut load: impl FnMut(&fontdb::Database, fontdb::ID) -> Option<T>,
) -> Option<T> {
    let mut query_generic = |generic: fontdb::Family<'_>, candidates: &[&str]| -> Option<T> {
        for &cand in candidates {
            if let Some(loaded) = query_family_with(db, cand, weight, style, &mut load) {
                return Some(loaded);
            }
        }
        let q = fontdb::Query {
            families: &[generic],
            weight,
            stretch: fontdb::Stretch::Normal,
            style,
        };
        db.query(&q).and_then(|id| load(db, id))
    };

    match tok.to_ascii_lowercase().as_str() {
        "serif" => query_generic(fontdb::Family::Serif, SERIF_CANDIDATES),
        "sans-serif" | "sans" | "sans serif" => {
            query_generic(fontdb::Family::SansSerif, SANS_CANDIDATES)
        }
        "monospace" | "mono" => query_generic(fontdb::Family::Monospace, MONO_CANDIDATES),
        _ => query_family_with(db, tok, weight, style, load),
    }
}

/// Resolve a comma-separated CSS `family_spec` strictly in token order across
/// `user_db -> fast_db (if provided & non-empty) -> lazy system_font_db()`.
pub fn load_family_spec_ordered_with<T>(
    user_db: Option<&fontdb::Database>,
    fast_db: Option<&fontdb::Database>,
    family_spec: &str,
    weight: fontdb::Weight,
    style: fontdb::Style,
    mut load: impl FnMut(&fontdb::Database, fontdb::ID) -> Option<T>,
) -> Option<T> {
    let mut full_sys_db: Option<&'static fontdb::Database> = None;
    for raw in family_spec.split(',') {
        let tok = raw.trim().trim_matches(|c| c == '\'' || c == '"');
        if tok.is_empty() {
            continue;
        }
        if let Some(udb) = user_db
            && let Some(loaded) = load_single_token_with(udb, tok, weight, style, &mut load)
        {
            return Some(loaded);
        }
        if let Some(fdb) = fast_db
            && !fdb.is_empty()
            && let Some(loaded) = load_single_token_with(fdb, tok, weight, style, &mut load)
        {
            return Some(loaded);
        }
        let sys_db = *full_sys_db.get_or_insert_with(system_font_db);
        if let Some(loaded) = load_single_token_with(sys_db, tok, weight, style, &mut load) {
            return Some(loaded);
        }
    }
    None
}

/// Load a styled (`Italic` / `BoldItalic`) face for `family_spec`, falling back to `SANS_CANDIDATES`.
pub fn load_styled_face_with<T>(
    family_spec: &str,
    user_db: Option<&fontdb::Database>,
    use_fast_db: bool,
    weight: fontdb::Weight,
    style: fontdb::Style,
    mut load: impl FnMut(&fontdb::Database, fontdb::ID) -> Option<T>,
) -> Option<T> {
    let mut try_in = |db: &fontdb::Database, fam: &str| -> Option<T> {
        for st in [style, fontdb::Style::Oblique] {
            let q = fontdb::Query {
                families: &[fontdb::Family::Name(fam)],
                weight,
                stretch: fontdb::Stretch::Normal,
                style: st,
            };
            if let Some(id) = db.query(&q)
                && let Some(loaded) = load(db, id)
            {
                return Some(loaded);
            }
            if style == fontdb::Style::Normal {
                break;
            }
        }
        None
    };

    let fast_db = use_fast_db.then(fast_system_font_db);
    if !family_spec.is_empty() {
        for raw in family_spec.split(',') {
            let tok = raw.trim().trim_matches(|c| c == '\'' || c == '"');
            if tok.is_empty() {
                continue;
            }
            if let Some(udb) = user_db
                && let Some(loaded) = try_in(udb, tok)
            {
                return Some(loaded);
            }
            if let Some(fdb) = fast_db
                && !fdb.is_empty()
                && let Some(loaded) = try_in(fdb, tok)
            {
                return Some(loaded);
            }
            if let Some(loaded) = try_in(system_font_db(), tok) {
                return Some(loaded);
            }
        }
    }
    for &cand in SANS_CANDIDATES {
        if let Some(udb) = user_db
            && !use_fast_db
            && let Some(loaded) = try_in(udb, cand)
        {
            return Some(loaded);
        }
        if let Some(fdb) = fast_db
            && !fdb.is_empty()
            && let Some(loaded) = try_in(fdb, cand)
        {
            return Some(loaded);
        }
        if let Some(loaded) = try_in(system_font_db(), cand) {
            return Some(loaded);
        }
    }
    None
}

/// Load a monospace face from `MONO_CANDIDATES` in the system font database.
pub fn load_mono_face_with<T>(
    mut load: impl FnMut(&fontdb::Database, fontdb::ID) -> Option<T>,
) -> Option<T> {
    let sys_db = system_font_db();
    for &cand in MONO_CANDIDATES {
        if let Some(loaded) = query_family_with(
            sys_db,
            cand,
            fontdb::Weight::NORMAL,
            fontdb::Style::Normal,
            &mut load,
        ) {
            return Some(loaded);
        }
    }
    None
}

/// Load a fallback Unicode sans-serif face from `FALLBACK_SANS_CANDIDATES`.
pub fn load_fallback_sans_with<T>(
    user_db: Option<&fontdb::Database>,
    use_fast_db: bool,
    mut load: impl FnMut(&fontdb::Database, fontdb::ID) -> Option<T>,
) -> Option<T> {
    let mut try_db = |db: &fontdb::Database| -> Option<T> {
        for &cand in FALLBACK_SANS_CANDIDATES {
            if let Some(loaded) = query_family_with(
                db,
                cand,
                fontdb::Weight::NORMAL,
                fontdb::Style::Normal,
                &mut load,
            ) {
                return Some(loaded);
            }
        }
        None
    };
    if let Some(udb) = user_db
        && let Some(loaded) = try_db(udb)
    {
        return Some(loaded);
    }
    if use_fast_db {
        let fdb = fast_system_font_db();
        if !fdb.is_empty()
            && let Some(loaded) = try_db(fdb)
        {
            return Some(loaded);
        }
    }
    try_db(system_font_db())
}

/// Load an italic/oblique fallback Unicode sans-serif face from `FALLBACK_SANS_CANDIDATES`.
pub fn load_fallback_sans_italic_with<T>(
    use_fast_db: bool,
    mut load: impl FnMut(&fontdb::Database, fontdb::ID) -> Option<T>,
) -> Option<T> {
    let mut try_db = |db: &fontdb::Database| -> Option<T> {
        for &cand in FALLBACK_SANS_CANDIDATES {
            for st in [fontdb::Style::Italic, fontdb::Style::Oblique] {
                let q = fontdb::Query {
                    families: &[fontdb::Family::Name(cand)],
                    weight: fontdb::Weight::NORMAL,
                    stretch: fontdb::Stretch::Normal,
                    style: st,
                };
                if let Some(id) = db.query(&q)
                    && let Some(loaded) = load(db, id)
                {
                    return Some(loaded);
                }
            }
        }
        None
    };
    if use_fast_db {
        let fdb = fast_system_font_db();
        if !fdb.is_empty()
            && let Some(loaded) = try_db(fdb)
        {
            return Some(loaded);
        }
    }
    try_db(system_font_db())
}

/// Load a fallback mathematical symbol font from `FALLBACK_MATH_CANDIDATES`.
pub fn load_fallback_math_with<T>(
    mut load: impl FnMut(&fontdb::Database, fontdb::ID) -> Option<T>,
) -> Option<T> {
    let sys_db = system_font_db();
    for &cand in FALLBACK_MATH_CANDIDATES {
        if let Some(loaded) = query_family_with(
            sys_db,
            cand,
            fontdb::Weight::NORMAL,
            fontdb::Style::Normal,
            &mut load,
        ) {
            return Some(loaded);
        }
    }
    None
}

/// Discover up to 16 fallback CJK/East Asian faces across `user_db`, `FALLBACK_CJK_CANDIDATES`,
/// and dynamic system-font scanning via [`is_cjk_family_name`].
pub fn load_fallback_cjk_with<T>(
    user_db: Option<&fontdb::Database>,
    mut load: impl FnMut(&fontdb::Database, fontdb::ID) -> Option<T>,
) -> Vec<T> {
    let mut out = Vec::new();
    let mut seen_families: Vec<String> = Vec::new();

    let mut push_family =
        |out: &mut Vec<T>, seen_families: &mut Vec<String>, db: &fontdb::Database, fam: &str| {
            if out.len() >= 16 || seen_families.iter().any(|s| s.eq_ignore_ascii_case(fam)) {
                return;
            }
            if let Some(loaded) = query_family_with(
                db,
                fam,
                fontdb::Weight::NORMAL,
                fontdb::Style::Normal,
                &mut load,
            ) {
                seen_families.push(fam.to_string());
                out.push(loaded);
            }
        };

    if let Some(udb) = user_db {
        for face in udb.faces() {
            if let Some((fam, _)) = face.families.first() {
                push_family(&mut out, &mut seen_families, udb, fam);
            }
        }
    }
    let sys_db = system_font_db();
    for &cand in FALLBACK_CJK_CANDIDATES {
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
        if is_cjk_family_name(fam) {
            push_family(&mut out, &mut seen_families, sys_db, fam);
        }
    }
    out
}
