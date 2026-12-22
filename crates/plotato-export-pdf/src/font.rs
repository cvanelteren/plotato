//! System font discovery via `fontdb`, OpenType advance metrics, and text positioning for `krilla`.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use krilla::color::rgb;
use krilla::geom::{PathBuilder, Point, Rect as KRect, Transform};
use krilla::num::NormalizedF32;
use krilla::paint::{Fill, FillRule, LineCap, LineJoin, Stroke};
use krilla::surface::Surface;
use krilla::text::{Font, TextDirection};
use plotato_layout::PositionedText;
use plotato_style::{
    Color, DEFAULT_LINESPACING, FontWeight, MathRun, MathRunStyle, TextAlign, TextVAlign,
    estimate_text_size, parse_mathtext_lines, valign_center_y_with_linespacing,
};

use crate::PdfError;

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

#[derive(Clone)]
pub(crate) struct LoadedFont {
    pub font: Font,
    metrics: Option<Arc<OpenTypeAdvance>>,
}

#[derive(Clone)]
pub(crate) struct FontPack {
    pub regular: LoadedFont,
    pub bold: LoadedFont,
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
        Ok(FontPack { regular, bold })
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
        Box::leak(Box::new(FontPack { regular, bold }))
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
        Box::leak(Box::new(FontPack { regular: reg, bold }))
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

    pub fn measure_line_width(&self, text: &str, font_size: f64, weight: FontWeight) -> f64 {
        let loaded = self.select(weight);
        if let Some(metrics) = &loaded.metrics {
            metrics.measure_width(text, font_size)
        } else {
            estimate_text_size(text, font_size, weight == FontWeight::Bold).0
        }
    }

    pub fn measure_runs_width(&self, runs: &[MathRun], font_size: f64, weight: FontWeight) -> f64 {
        let mut total = 0.0_f64;
        for run in runs {
            let run_fs = match run.style {
                MathRunStyle::Normal => font_size,
                MathRunStyle::Superscript | MathRunStyle::Subscript => (font_size * 0.70).max(1.0),
            };
            total += self.measure_line_width(&run.text, run_fs, weight);
        }
        total
    }
}

fn draw_math_runs_line(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    runs: &[MathRun],
    start_x: f64,
    baseline_y: f64,
    font_size: f64,
    weight: FontWeight,
) {
    let loaded = fonts.select(weight);
    let mut pen_x = start_x;
    for run in runs {
        if run.text.is_empty() {
            continue;
        }
        let (run_fs, y_off) = match run.style {
            MathRunStyle::Normal => (font_size, 0.0),
            MathRunStyle::Superscript => ((font_size * 0.70).max(1.0), -0.32 * font_size),
            MathRunStyle::Subscript => ((font_size * 0.70).max(1.0), 0.24 * font_size),
        };
        surface.draw_text(
            Point::from_xy(pen_x as f32, (baseline_y + y_off) as f32),
            loaded.font.clone(),
            run_fs as f32,
            &run.text,
            false,
            TextDirection::Auto,
        );
        pen_x += fonts.measure_line_width(&run.text, run_fs, weight);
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
    let lines = parse_mathtext_lines(&pt.text);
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
    let lines = parse_mathtext_lines(text);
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

        draw_math_runs_line(surface, fonts, line, start_x, baseline_y, font_size, weight);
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
    let lines = parse_mathtext_lines(text);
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
    let max_w = lines
        .iter()
        .map(|line| fonts.measure_runs_width(line, font_size, weight))
        .fold(0.0_f64, f64::max);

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
        let total_h = (n_lines as f64) * line_height;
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

    let draw_lines = |surface: &mut Surface<'_>| {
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
            let line_center_y = cy - total_offset + idx as f64 * line_height;
            let baseline_y = line_center_y + 0.34 * font_size;
            draw_math_runs_line(surface, fonts, line, start_x, baseline_y, font_size, weight);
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
}
