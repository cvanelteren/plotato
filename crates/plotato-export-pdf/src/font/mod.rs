//! System font discovery via `fontdb`, OpenType advance metrics, and text positioning for `krilla`.

mod annotation;
mod opentype;
mod render;

#[cfg(test)]
pub(crate) use annotation::annotation_rotation_transform;
pub(crate) use annotation::{StyledAnnotation, draw_annotation_styled};
pub(crate) use render::{
    AnchoredTextStyle, draw_positioned_text, draw_positioned_text_with_halo, draw_text_anchored,
};

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use krilla::text::Font;
use plotato_core::TextMode;
use plotato_style::font_metrics::{
    AsciiShapingTable, load_best_font_with_user_priority, load_best_normal_font_with,
    load_fallback_cjk_with, load_fallback_math_with, load_fallback_sans_italic_with,
    load_fallback_sans_with, load_family_spec_ordered_with, load_mono_face_with,
    load_styled_face_with, registered_font_db, system_font_db,
};
use plotato_style::{
    FontWeight, MathFontStyle, MathRun, MathRunStyle, estimate_text_size, has_rich_mathtext,
    is_combining_mark, parse_mathtext_lines, parse_plain_text_lines,
};

use crate::PdfError;
use opentype::OpenTypeAdvance;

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
pub(super) fn pdf_parse_lines(text: &str) -> Vec<Vec<MathRun>> {
    if active_pdf_text_mode() == TextMode::Plain {
        parse_plain_text_lines(text)
    } else {
        parse_mathtext_lines(text)
    }
}

#[inline]
pub(super) fn pdf_has_rich_mathtext(text: &str) -> bool {
    active_pdf_text_mode() == TextMode::MathText && has_rich_mathtext(text)
}

#[derive(Clone)]
pub(crate) struct LoadedFont {
    pub font: Font,
    metrics: Option<Arc<OpenTypeAdvance>>,
    pub(super) ascii_shaper: Option<Arc<AsciiShapingTable>>,
}

impl LoadedFont {
    #[inline]
    pub(super) fn has_char(&self, ch: char) -> bool {
        self.metrics.as_ref().is_none_or(|m| m.has_char(ch))
    }

    pub(super) fn measure_width(&self, text: &str, font_size: f64, bold: bool) -> f64 {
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

static DEFAULT_FONTS: OnceLock<Result<FontPack, String>> = OnceLock::new();
static CUSTOM_DEFAULT_FONTS: OnceLock<CustomDefaultFontsCache> = OnceLock::new();
static FAMILY_FONTS_CACHE: OnceLock<FamilyFontsCache> = OnceLock::new();

fn load_system_default_fonts() -> Result<&'static FontPack, PdfError> {
    let res = DEFAULT_FONTS.get_or_init(|| {
        let db = system_font_db();
        let regular = load_best_normal_font_with(db, fontdb::Weight::NORMAL, try_load_face)
            .ok_or_else(|| {
                "no usable TrueType/OpenType font found in system font database".to_string()
            })?;
        let bold = load_best_normal_font_with(db, fontdb::Weight::BOLD, try_load_face)
            .unwrap_or_else(|| regular.clone());
        Ok(FontPack::new(regular, bold, String::new(), None))
    });
    match res {
        Ok(pack) => Ok(pack),
        Err(msg) => Err(PdfError::Generation(msg.clone())),
    }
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
    let generation = plotato_style::font_registry_generation();
    if generation == 0 {
        return load_system_default_fonts();
    }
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
        let regular = load_best_font_with_user_priority(
            &user_db,
            sys_db,
            fontdb::Weight::NORMAL,
            try_load_face,
        )
        .ok_or_else(|| {
            PdfError::Generation(
                "no usable TrueType/OpenType font found in registered or system fonts".to_string(),
            )
        })?;
        let bold = load_best_font_with_user_priority(
            &user_db,
            sys_db,
            fontdb::Weight::BOLD,
            try_load_face,
        )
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

/// Load a [`FontPack`] matching a theme's `font_family` (supporting comma-separated CSS/rc
/// stacks like `"STIXGeneral, DejaVu Serif, serif"`, `"serif"`, `"monospace"`, or custom names).
pub(crate) fn load_fonts_for_family(family_spec: &str) -> Result<&'static FontPack, PdfError> {
    let trimmed = family_spec.trim();
    let generation = plotato_style::font_registry_generation();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("TeX Gyre Heros")
        || trimmed.eq_ignore_ascii_case("sans-serif")
        || (generation == 0
            && trimmed
                .eq_ignore_ascii_case("TeX Gyre Heros, DejaVu Sans, Helvetica, Arial, sans-serif"))
    {
        return load_default_fonts();
    }

    let cache_key = (generation, trimmed.to_string());
    let lock = FAMILY_FONTS_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Some(&pack) = lock
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&cache_key)
    {
        return Ok(pack);
    }

    let user_db_arc = if generation > 0 {
        Some(registered_font_db(generation))
    } else {
        None
    };
    let user_db = user_db_arc.as_deref().filter(|db| !db.is_empty());

    let regular = load_family_spec_ordered_with(
        user_db,
        None,
        trimmed,
        fontdb::Weight::NORMAL,
        fontdb::Style::Normal,
        try_load_face,
    );
    let pack: &'static FontPack = if let Some(reg) = regular {
        let bold = load_family_spec_ordered_with(
            user_db,
            None,
            trimmed,
            fontdb::Weight::BOLD,
            fontdb::Style::Normal,
            try_load_face,
        )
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

fn try_load_face(db: &fontdb::Database, id: fontdb::ID) -> Option<LoadedFont> {
    db.with_face_data(id, |bytes, index| {
        let owned = Arc::new(bytes.to_vec());
        let font = Font::new(owned.clone().into(), index)?;
        let metrics = OpenTypeAdvance::parse(&owned, index).map(Arc::new);
        let ascii_shaper = AsciiShapingTable::from_bytes(&owned, index).map(Arc::new);
        Some(LoadedFont {
            font,
            metrics,
            ascii_shaper,
        })
    })
    .flatten()
}

impl FontPack {
    #[inline]
    pub(crate) fn select(&self, weight: FontWeight) -> &LoadedFont {
        match weight {
            FontWeight::Bold => &self.bold,
            FontWeight::Normal | FontWeight::Medium => &self.regular,
        }
    }

    fn load_styled_face(&self, weight: fontdb::Weight, style: fontdb::Style) -> Option<LoadedFont> {
        load_styled_face_with(
            &self.family_spec,
            self.user_db.as_deref(),
            false,
            weight,
            style,
            try_load_face,
        )
    }

    pub(super) fn select_math_style(&self, style: MathFontStyle) -> &LoadedFont {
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
                .get_or_init(|| load_mono_face_with(try_load_face))
                .as_ref()
                .unwrap_or(&self.regular),
        }
    }

    fn fallback_sans_font(&self) -> Option<&LoadedFont> {
        self.fallback_sans
            .get_or_init(|| load_fallback_sans_with(None, false, try_load_face))
            .as_ref()
    }

    fn fallback_sans_italic_font(&self) -> Option<&LoadedFont> {
        self.fallback_sans_italic
            .get_or_init(|| load_fallback_sans_italic_with(false, try_load_face))
            .as_ref()
    }

    fn fallback_math_font(&self) -> Option<&LoadedFont> {
        self.fallback_math
            .get_or_init(|| load_fallback_math_with(try_load_face))
            .as_ref()
    }

    fn fallback_cjk_fonts(&self) -> &[LoadedFont] {
        self.fallback_cjk
            .get_or_init(|| load_fallback_cjk_with(self.user_db.as_deref(), try_load_face))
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

    pub(super) fn split_fallback_runs<'a>(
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

    pub(crate) fn measure_line_width(&self, text: &str, font_size: f64, weight: FontWeight) -> f64 {
        self.measure_line_width_styled(text, font_size, weight, false)
    }

    pub(crate) fn measure_line_width_styled(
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

    pub(crate) fn measure_runs_width(
        &self,
        runs: &[MathRun],
        font_size: f64,
        weight: FontWeight,
    ) -> f64 {
        self.measure_runs_width_styled(runs, font_size, weight, false)
    }

    pub(crate) fn measure_runs_width_styled(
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

    #[test]
    fn ascii_fast_shaper_produces_byte_identical_pdf_to_rustybuzz() {
        let pack = load_default_fonts().expect("default font pack");
        let face = &pack.regular;
        let samples = [
            "0.0",
            "-10.5",
            "100.25",
            "Time (t)",
            "Amplitude (A)",
            "AVATAR To Va Wa Te",
            "Scatter Correlation",
            "Damped Oscillation",
            "Histogram",
            "Heatmap",
            "fi fl ffi ffl",
            "0123456789.,-+:;()[]%",
        ];
        let shaper = face.ascii_shaper.as_deref();
        let mut fast_hits = 0usize;
        for s in samples {
            let mut raw = Vec::new();
            let used_fast = shaper.is_some_and(|tbl| tbl.shape_ascii(s, &mut raw));
            if used_fast {
                fast_hits += 1;
            }
            let mut doc_fast = krilla::Document::new();
            {
                let mut page = doc_fast.start_page();
                let mut surf = page.surface();
                render::draw_text_with_fallback(
                    &mut surf,
                    pack,
                    face,
                    s,
                    [40.0, 60.0],
                    render::GlyphRunStyle {
                        font_size: 10.0,
                        bold: false,
                        italic: false,
                    },
                );
                surf.finish();
                page.finish();
            }
            let pdf_fast = doc_fast.finish().expect("fast pdf");

            let mut doc_rb = krilla::Document::new();
            {
                let mut page = doc_rb.start_page();
                let mut surf = page.surface();
                surf.draw_text(
                    krilla::geom::Point::from_xy(40.0, 60.0),
                    face.font.clone(),
                    10.0,
                    s,
                    false,
                    krilla::text::TextDirection::Auto,
                );
                surf.finish();
                page.finish();
            }
            let pdf_rb = doc_rb.finish().expect("rustybuzz pdf");
            assert_eq!(
                pdf_fast, pdf_rb,
                "PDF mismatch between AsciiShapingTable (used_fast={used_fast}) and rustybuzz for {s:?}"
            );
        }
        if shaper.is_some() {
            // Numeric tick labels and plain punctuation are free of `ccmp`/`liga` rules across
            // standard OpenType sans fonts (DejaVu Sans, Arial, Liberation Sans, TeX Gyre Heros).
            assert!(
                fast_hits >= 4,
                "expected ASCII fast shaper to hit on >=4 samples, got {fast_hits}"
            );
        }
    }
}
