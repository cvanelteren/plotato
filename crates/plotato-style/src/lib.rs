//! Plotato styling, UltraPlot 2.7 visual defaults, perceptual colormaps, and color cycles.

pub(crate) mod catalog;
pub mod color;
pub mod colormap;
pub mod cvd;
pub mod cycle;
pub mod fmt_fast;
#[cfg(not(target_arch = "wasm32"))]
pub mod font_metrics;
pub mod fonts;
pub(crate) mod heros_metrics;
pub mod hypsometric;
pub mod journal;
pub mod mathtext;
pub mod mathtext_layout;
pub mod mhchem;
pub mod palettes;
mod text_cache;
pub mod theme;
pub mod typst_metrics;

pub use color::{Color, StyleError, parse_color, parse_color_with_cycle};
pub use colormap::Colormap;
pub use cvd::{
    CvdPairConflict, CvdType, check_palette_cvd, ciede2000, cvd_linear_matrix, linear_to_srgb,
    perceptual_delta_e, rgb_to_lab, simulate_cvd_hex, simulate_cvd_rgb, simulate_cvd_rgb_f64,
    simulate_cvd_rgba_buffer, srgb_to_linear, try_simulate_cvd_hex, try_simulate_cvd_rgb,
    try_simulate_cvd_rgb_f64, try_simulate_cvd_rgba_buffer, wcag_contrast_ratio,
    wcag_contrast_ratio_f64, wcag_contrast_ratio_rgba_f64,
};
pub use cycle::ColorCycle;
pub use fonts::{
    clear_registered_fonts, font_registry_generation, register_font_bytes, register_font_dir,
    register_font_file, registered_font_bytes, registered_font_paths,
};
#[doc(hidden)]
pub use heros_metrics::CanonicalFontMetricsGuard;
pub use hypsometric::{HYPSOMETRIC_COLORMAP_NAMES, is_hypsometric_colormap};
pub use journal::{JOURNAL_PRESET_NAMES, JournalPreset, MM_PER_INCH};
#[doc(hidden)]
pub use mathtext::command_terminating_space_len;
pub use mathtext::{
    MathRun, MathRunStyle, format_mathtext, is_combining_mark, is_math_alphanumeric_char,
    is_math_symbol_fallback_char, parse_mathtext_lines, parse_mathtext_runs,
};
pub use mathtext_layout::{
    MathFontStyle, MathLayout, MathLineLayout, MathPrimitive, MathSpan, has_rich_mathtext,
    layout_mathtext, layout_mathtext_with_linespacing, layout_mathtext_with_linespacing_styled,
};
pub use mhchem::{expand_mhchem_in_text, format_chem_formula};
pub use palettes::{
    CURATED_PALETTES, PaletteDef, PaletteKind, PaletteMetrics, all_palettes, curated_palette_names,
    lookup_palette,
};
pub use theme::{
    DEFAULT_LINESPACING, FontWeight, HatchPattern, LineCap, LineStyle, MarkerShape,
    SpineVisibility, TextAlign, TextVAlign, Theme, TickDirection, normalize_dash_pattern,
    valign_center_y, valign_center_y_with_linespacing,
};
pub use typst_metrics::{
    has_typst_inline_bold, has_typst_tall_math, strip_typst_markup_for_metrics,
};

/// Convert inches to typographic points (`1 in = 72 pt`).
#[inline]
pub fn inches_to_pt(inches: f64) -> f64 {
    inches * 72.0
}

/// Convert typographic points to inches (`1 in = 72 pt`).
#[inline]
pub fn pt_to_inches(pt: f64) -> f64 {
    pt / 72.0
}

/// Convert em units to points given a base font size in points.
#[inline]
pub fn em_to_pt(em: f64, fontsize_pt: f64) -> f64 {
    em * fontsize_pt
}

/// Convert points to pixels at a given DPI.
#[inline]
pub fn pt_to_px(pt: f64, dpi: f64) -> f64 {
    pt * dpi / 72.0
}

/// Deterministic heuristic text bounding box estimation `(width_pt, height_pt)` calibrated for
/// Helvetica / Arial / TeX Gyre Heros without reading any font files.
///
/// Strings containing `$` are measured after [`format_mathtext`] conversion so layout
/// reserves the approximate rendered width rather than raw LaTeX command length.
pub fn estimate_text_size(text: &str, font_size_pt: f64, bold: bool) -> (f64, f64) {
    estimate_text_size_with_linespacing(text, font_size_pt, bold, DEFAULT_LINESPACING)
}

/// Explicit alias for the pure heuristic text bounding box estimator (useful for benchmarking
/// real glyph metrics vs heuristic error).
#[inline]
pub fn estimate_text_size_heuristic(text: &str, font_size_pt: f64, bold: bool) -> (f64, f64) {
    estimate_text_size_with_linespacing(text, font_size_pt, bold, DEFAULT_LINESPACING)
}

/// Pure heuristic text bounding box estimator with explicit `linespacing` and family width scale.
#[inline]
pub fn estimate_text_size_heuristic_for_family(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    font_family: &str,
) -> (f64, f64) {
    let (w, h) = estimate_text_size_with_linespacing(text, font_size_pt, bold, DEFAULT_LINESPACING);
    let scale = font_family_width_scale(font_family);
    if scale == 1.0 { (w, h) } else { (w * scale, h) }
}

/// Horizontal width scale factor for a requested primary font family relative to
/// Helvetica / TeX Gyre Heros (`1.0`).
#[inline]
pub fn font_family_width_scale(font_family: &str) -> f64 {
    let primary = font_family
        .split(',')
        .next()
        .unwrap_or("")
        .trim()
        .trim_matches('"')
        .trim_matches('\'')
        .to_ascii_lowercase();
    if primary.starts_with("dejavu sans mono") || primary.starts_with("dejavu serif") {
        1.08
    } else if primary.starts_with("dejavu sans") {
        1.10
    } else {
        1.0
    }
}

/// Measure the exact horizontal advance width (in points) of a plain text run using real
/// `ttf-parser` glyph advances on native targets, falling back cleanly to heuristic advances on
/// `wasm32` or completely fontless hosts.
pub fn measure_plain_run_width(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    italic: bool,
    font_family: &str,
) -> f64 {
    if text.is_empty() || !font_size_pt.is_finite() || font_size_pt <= 0.0 {
        return 0.0;
    }
    text_cache::cached_plain_run_width(text, font_size_pt, bold, italic, font_family, || {
        if heros_metrics::is_canonical_metrics_active() {
            return heros_metrics::measure_canonical_width(
                text,
                font_size_pt,
                bold,
                italic,
                font_family,
            );
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(real_w) = font_metrics::measure_plain_run_width_real(
                text,
                font_size_pt,
                bold,
                italic,
                font_family,
            ) {
                return real_w;
            }
        }
        heros_metrics::measure_canonical_width(text, font_size_pt, bold, italic, font_family)
    })
}

/// Measure text bounding box `(width_pt, height_pt)` for `font_family` using real zero-copy
/// OpenType/TrueType glyph metrics on native targets (and rich 2D mathtext layout when `text`
/// contains fractions, radicals, matrices, over/under bars, or extensible delimiters).
///
/// Falls back cleanly to [`estimate_text_size_heuristic_for_family`] on `wasm32` or fontless hosts.
pub fn measure_text_size_for_family(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    font_family: &str,
) -> (f64, f64) {
    measure_text_size_for_family_with_linespacing(
        text,
        font_size_pt,
        bold,
        DEFAULT_LINESPACING,
        font_family,
    )
}

/// Measure text bounding box `(width_pt, height_pt)` with explicit `linespacing` using real glyph
/// metrics and 2D mathtext layout.
pub fn measure_text_size_for_family_with_linespacing(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    linespacing: f64,
    font_family: &str,
) -> (f64, f64) {
    measure_text_size_for_family_styled(text, font_size_pt, bold, false, linespacing, font_family)
}

/// Measure text bounding box `(width_pt, height_pt)` with explicit `bold`, `italic`, and
/// `linespacing` using real glyph metrics and 2D mathtext layout.
pub fn measure_text_size_for_family_styled(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    italic: bool,
    linespacing: f64,
    font_family: &str,
) -> (f64, f64) {
    if text.is_empty() {
        return (0.0, font_size_pt);
    }
    let ls = if linespacing.is_finite() && linespacing > 0.0 {
        linespacing
    } else {
        DEFAULT_LINESPACING
    };
    text_cache::cached_text_size_styled(text, font_size_pt, bold, italic, ls, font_family, || {
        // Fast path: plain single-line text without `$`, `\`, `\n`, or `\r` skips
        // mathtext scanning and `Vec<Vec<MathRun>>` allocation completely.
        if !text
            .as_bytes()
            .iter()
            .any(|&b| matches!(b, b'$' | b'\\' | b'\n' | b'\r'))
        {
            let w = measure_plain_run_width(text, font_size_pt, bold, italic, font_family);
            return (w, font_size_pt * ls);
        }

        if mathtext_layout::has_rich_mathtext(text) {
            let layout = mathtext_layout::layout_mathtext_with_linespacing_styled(
                text,
                font_size_pt,
                bold,
                italic,
                ls,
                font_family,
            );
            return (layout.width_pt, layout.height_pt);
        }

        let lines = mathtext::parse_mathtext_lines(text);
        if lines.is_empty() {
            return (0.0, font_size_pt);
        }
        let mut max_line_w = 0.0_f64;
        for line_runs in &lines {
            let mut w = 0.0_f64;
            for run in line_runs {
                let run_fs = match run.style {
                    mathtext::MathRunStyle::Normal => font_size_pt,
                    mathtext::MathRunStyle::Superscript | mathtext::MathRunStyle::Subscript => {
                        (font_size_pt * 0.70).max(1.0)
                    }
                };
                w += measure_plain_run_width(
                    &run.text,
                    run_fs,
                    bold,
                    run.effective_italic(italic),
                    font_family,
                );
            }
            if w > max_line_w {
                max_line_w = w;
            }
        }
        let height = (lines.len().max(1) as f64) * font_size_pt * ls;
        (max_line_w, height)
    })
}

/// Parse text into plain literal lines without `$...$` mathtext or `\ce{...}` expansion.
pub fn parse_plain_text_lines(text: &str) -> Vec<Vec<MathRun>> {
    if text.is_empty() {
        return Vec::new();
    }
    text.split('\n')
        .map(|line| {
            let clean = line.strip_suffix('\r').unwrap_or(line);
            if clean.is_empty() {
                Vec::new()
            } else {
                vec![MathRun {
                    text: clean.to_string(),
                    style: MathRunStyle::Normal,
                    italic: false,
                    in_math: false,
                }]
            }
        })
        .collect()
}

/// Measure plain literal text bounding box `(width_pt, height_pt)` without `$...$` math parsing.
pub fn measure_plain_text_size_for_family_styled(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    italic: bool,
    linespacing: f64,
    font_family: &str,
) -> (f64, f64) {
    if text.is_empty() {
        return (0.0, font_size_pt);
    }
    let ls = if linespacing.is_finite() && linespacing > 0.0 {
        linespacing
    } else {
        DEFAULT_LINESPACING
    };
    let mut max_line_w = 0.0_f64;
    let mut n_lines = 0usize;
    for line in text.split('\n') {
        n_lines += 1;
        let clean = line.strip_suffix('\r').unwrap_or(line);
        let w = measure_plain_run_width(clean, font_size_pt, bold, italic, font_family);
        if w > max_line_w {
            max_line_w = w;
        }
    }
    let height = (n_lines.max(1) as f64) * font_size_pt * ls;
    (max_line_w, height)
}

/// Measure Typst-markup text bounding box `(width_pt, height_pt)` using stripped visible text.
pub fn measure_typst_text_size_for_family_styled(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    italic: bool,
    linespacing: f64,
    font_family: &str,
) -> (f64, f64) {
    if text.is_empty() {
        return (0.0, font_size_pt);
    }
    let visible = strip_typst_markup_for_metrics(text);
    let eff_bold = bold || has_typst_inline_bold(text);
    let (w, mut h) = measure_plain_text_size_for_family_styled(
        &visible,
        font_size_pt,
        eff_bold,
        italic,
        linespacing,
        font_family,
    );
    if has_typst_tall_math(text) {
        h *= 1.35;
    }
    (w, h)
}

/// Mode controlling how text is measured and clipped for bounding boxes and arrows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextMetricsMode {
    #[default]
    MathText,
    Typst,
    Plain,
}

/// Measure text bounding box `(width_pt, height_pt)` respecting `mode`, `bold`, `italic`,
/// `linespacing`, and `font_family`.
pub fn measure_text_size_for_mode_styled(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    italic: bool,
    linespacing: f64,
    font_family: &str,
    mode: TextMetricsMode,
) -> (f64, f64) {
    match mode {
        TextMetricsMode::MathText => measure_text_size_for_family_styled(
            text,
            font_size_pt,
            bold,
            italic,
            linespacing,
            font_family,
        ),
        TextMetricsMode::Typst => measure_typst_text_size_for_family_styled(
            text,
            font_size_pt,
            bold,
            italic,
            linespacing,
            font_family,
        ),
        TextMetricsMode::Plain => measure_plain_text_size_for_family_styled(
            text,
            font_size_pt,
            bold,
            italic,
            linespacing,
            font_family,
        ),
    }
}

/// Font-family-aware text bounding box measurement `(width_pt, height_pt)`.
///
/// Uses real zero-copy OpenType/TrueType glyph metrics via [`measure_text_size_for_family`] on
/// native targets and falls back cleanly to heuristic metrics on `wasm32` or fontless hosts.
pub fn estimate_text_size_for_family(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    font_family: &str,
) -> (f64, f64) {
    measure_text_size_for_family(text, font_size_pt, bold, font_family)
}

pub fn estimate_text_size_for_family_with_linespacing(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    linespacing: f64,
    font_family: &str,
) -> (f64, f64) {
    measure_text_size_for_family_with_linespacing(
        text,
        font_size_pt,
        bold,
        linespacing,
        font_family,
    )
}

/// Return `true` when `ch` is a fullwidth CJK ideograph, Kana, Hangul syllable,
/// CJK symbol/punctuation, or fullwidth form (~1.0 em advance).
#[inline]
pub fn is_cjk_wide_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x1100..=0x11FF   // Hangul Jamo
        | 0x2E80..=0x2FDF // CJK Radicals Supplement & Kangxi Radicals
        | 0x2FF0..=0x303F // Ideographic Description & CJK Symbols and Punctuation
        | 0x3040..=0x30FF // Hiragana & Katakana
        | 0x3100..=0x31EF // Bopomofo, Hangul Compat Jamo, Kanbun, CJK Strokes
        | 0x31F0..=0x33FF // Katakana Extensions, Enclosed CJK, CJK Compatibility
        | 0x3400..=0x4DBF // CJK Unified Ideographs Extension A
        | 0x4E00..=0x9FFF // CJK Unified Ideographs
        | 0xA000..=0xA4CF // Yi Syllables & Radicals
        | 0xAC00..=0xD7AF // Hangul Syllables
        | 0xF900..=0xFAFF // CJK Compatibility Ideographs
        | 0xFE10..=0xFE6F // Vertical & CJK Compatibility Forms
        | 0xFF01..=0xFF60 // Fullwidth ASCII & Punctuation
        | 0xFFE0..=0xFFE6 // Fullwidth Currency & Symbols
        | 0x20000..=0x3FFFF // CJK Unified Ideographs Extensions B-G
    )
}

/// Return `true` if `text` contains any CJK / fullwidth East Asian character.
#[inline]
pub fn contains_cjk(text: &str) -> bool {
    text.chars().any(is_cjk_wide_char)
}

#[inline]
pub(crate) fn heuristic_char_advance_em(ch: char) -> f64 {
    if is_cjk_wide_char(ch) {
        return 1.0;
    }
    if matches!(ch as u32, 0xFF61..=0xFFDC) {
        // Halfwidth Katakana / Hangul forms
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

pub fn estimate_text_size_with_linespacing(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    linespacing: f64,
) -> (f64, f64) {
    if text.is_empty() {
        return (0.0, font_size_pt);
    }
    let bold_factor = if bold { 1.06 } else { 1.0 };
    let ls = if linespacing.is_finite() && linespacing > 0.0 {
        linespacing
    } else {
        DEFAULT_LINESPACING
    };
    let lines = mathtext::parse_mathtext_lines(text);
    if lines.is_empty() {
        return (0.0, font_size_pt);
    }
    let mut max_line_w = 0.0_f64;
    for line_runs in &lines {
        let mut w = 0.0_f64;
        for run in line_runs {
            let run_scale = match run.style {
                mathtext::MathRunStyle::Normal => 1.0,
                mathtext::MathRunStyle::Superscript | mathtext::MathRunStyle::Subscript => 0.70,
            };
            for ch in run.text.chars() {
                if mathtext::is_combining_mark(ch) {
                    continue;
                }
                let adv = heuristic_char_advance_em(ch);
                w += adv * font_size_pt * run_scale * bold_factor;
            }
        }
        if w > max_line_w {
            max_line_w = w;
        }
    }
    let height = (lines.len().max(1) as f64) * font_size_pt * ls;
    (max_line_w, height)
}

/// Clip an arrow's tail `(sx, sy)` against the padded bounding box of text anchored at `(sx, sy)`
/// so the arrow shaft exits cleanly from the text box perimeter toward `(tx, ty)`.
#[allow(clippy::too_many_arguments)]
pub fn clip_arrow_tail_to_text_bbox(
    sx: f64,
    sy: f64,
    tx: f64,
    ty: f64,
    text: &str,
    font_size: f64,
    ha: TextAlign,
    va: TextVAlign,
    pad_pt: f64,
) -> (f64, f64) {
    clip_arrow_tail_to_text_bbox_for_family(sx, sy, tx, ty, text, font_size, ha, va, pad_pt, "")
}

/// Font-family-aware variant of [`clip_arrow_tail_to_text_bbox`] using real glyph metrics for
/// `font_family` (e.g. `DejaVu Sans Mono`, `DejaVu Serif`, custom stacks).
#[allow(clippy::too_many_arguments)]
pub fn clip_arrow_tail_to_text_bbox_for_family(
    sx: f64,
    sy: f64,
    tx: f64,
    ty: f64,
    text: &str,
    font_size: f64,
    ha: TextAlign,
    va: TextVAlign,
    pad_pt: f64,
    font_family: &str,
) -> (f64, f64) {
    clip_arrow_tail_to_text_bbox_styled(
        sx,
        sy,
        tx,
        ty,
        text,
        font_size,
        false,
        false,
        None,
        0.0,
        ha,
        va,
        pad_pt,
        font_family,
    )
}

/// Full styled + rotation-aware variant of [`clip_arrow_tail_to_text_bbox`].
///
/// Transforms the arrow ray `(sx, sy) -> (tx, ty)` into the text box's local coordinate frame
/// rotated by `-rotation_deg` around `(sx, sy)` (screen Y-down CW-positive convention, matching
/// SVG `rotate(deg, x, y)`), clips against the padded axis-aligned box measured with `bold`,
/// `italic`, `linespacing`, and `font_family`, and maps the exit point back to canvas space.
#[allow(clippy::too_many_arguments)]
pub fn clip_arrow_tail_to_text_bbox_styled(
    sx: f64,
    sy: f64,
    tx: f64,
    ty: f64,
    text: &str,
    font_size: f64,
    bold: bool,
    italic: bool,
    linespacing: Option<f64>,
    rotation_deg: f64,
    ha: TextAlign,
    va: TextVAlign,
    pad_pt: f64,
    font_family: &str,
) -> (f64, f64) {
    clip_arrow_tail_to_text_bbox_styled_for_mode(
        sx,
        sy,
        tx,
        ty,
        text,
        font_size,
        bold,
        italic,
        linespacing,
        rotation_deg,
        ha,
        va,
        pad_pt,
        font_family,
        TextMetricsMode::MathText,
    )
}

/// Text-mode-aware variant of [`clip_arrow_tail_to_text_bbox_styled`].
#[allow(clippy::too_many_arguments)]
pub fn clip_arrow_tail_to_text_bbox_styled_for_mode(
    sx: f64,
    sy: f64,
    tx: f64,
    ty: f64,
    text: &str,
    font_size: f64,
    bold: bool,
    italic: bool,
    linespacing: Option<f64>,
    rotation_deg: f64,
    ha: TextAlign,
    va: TextVAlign,
    pad_pt: f64,
    font_family: &str,
    mode: TextMetricsMode,
) -> (f64, f64) {
    if text.trim().is_empty()
        || !sx.is_finite()
        || !sy.is_finite()
        || !tx.is_finite()
        || !ty.is_finite()
    {
        return (sx, sy);
    }
    let dx = tx - sx;
    let dy = ty - sy;
    let len = dx.hypot(dy);
    if !len.is_finite() || len <= 1e-6 {
        return (sx, sy);
    }

    let fs = if font_size.is_finite() && font_size > 0.0 {
        font_size
    } else {
        9.0
    };
    let ls = linespacing
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(DEFAULT_LINESPACING);
    let pad = if pad_pt.is_finite() && pad_pt >= 0.0 {
        pad_pt
    } else {
        2.5
    };
    let (tw, th) = measure_text_size_for_mode_styled(text, fs, bold, italic, ls, font_family, mode);
    let n_lines = text.split('\n').count().max(1);
    let (x0, x1) = match ha {
        TextAlign::Left => (0.0, tw),
        TextAlign::Center => (-0.5 * tw, 0.5 * tw),
        TextAlign::Right => (-tw, 0.0),
    };
    let cy_off = valign_center_y_with_linespacing(0.0, va, fs, n_lines, ls);
    let y0 = cy_off - 0.5 * th;
    let y1 = cy_off + 0.5 * th;

    let min_x = x0 - pad;
    let max_x = x1 + pad;
    let min_y = y0 - pad;
    let max_y = y1 + pad;

    // Rotate ray direction (dx, dy) into the text box's unrotated local frame around (sx, sy).
    let rot = if rotation_deg.is_finite() && rotation_deg.abs() > 1e-6 {
        rotation_deg
    } else {
        0.0
    };
    let (ldx, ldy) = if rot != 0.0 {
        let (sin_r, cos_r) = rot.to_radians().sin_cos();
        (dx * cos_r + dy * sin_r, -dx * sin_r + dy * cos_r)
    } else {
        (dx, dy)
    };

    let (t_enter_x, t_exit_x) = if ldx.abs() > 1e-12 {
        let a = min_x / ldx;
        let b = max_x / ldx;
        (a.min(b), a.max(b))
    } else if 0.0 < min_x || 0.0 > max_x {
        return (sx, sy);
    } else {
        (f64::NEG_INFINITY, f64::INFINITY)
    };

    let (t_enter_y, t_exit_y) = if ldy.abs() > 1e-12 {
        let a = min_y / ldy;
        let b = max_y / ldy;
        (a.min(b), a.max(b))
    } else if 0.0 < min_y || 0.0 > max_y {
        return (sx, sy);
    } else {
        (f64::NEG_INFINITY, f64::INFINITY)
    };

    let t_enter = t_enter_x.max(t_enter_y);
    let t_exit = t_exit_x.min(t_exit_y);
    if !t_exit.is_finite() || t_exit < t_enter.max(0.0) || t_exit <= 0.0 {
        return (sx, sy);
    }

    let t_clip = t_exit.clamp(0.0, 1.0);
    (sx + t_clip * dx, sy + t_clip * dy)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hatch_parser_accepts_serialized_variant_names() {
        let cases = [
            ("Slash", HatchPattern::Slash),
            ("BackSlash", HatchPattern::BackSlash),
            ("Cross", HatchPattern::Cross),
            ("Plus", HatchPattern::Plus),
            ("Horizontal", HatchPattern::Horizontal),
            ("Vertical", HatchPattern::Vertical),
            ("Dots", HatchPattern::Dots),
        ];
        for (name, want) in cases {
            assert_eq!(HatchPattern::from_str_spec(name), Some(want), "{name}");
            // Round trip: the serde name of every variant parses back to it.
            let ser = serde_json::to_value(want).unwrap();
            assert_eq!(
                HatchPattern::from_str_spec(ser.as_str().unwrap()),
                Some(want)
            );
        }
        assert_eq!(HatchPattern::from_str_spec("x"), Some(HatchPattern::Cross));
        assert_eq!(HatchPattern::from_str_spec("bogus"), None);
    }

    #[test]
    fn clip_arrow_tail_respects_rotation_and_style() {
        let (tw, th) = measure_text_size_for_family_styled(
            "WWWWWW",
            16.0,
            false,
            false,
            DEFAULT_LINESPACING,
            "",
        );
        assert!(tw > th * 2.5, "expected wide string: tw={tw}, th={th}");

        // Arrow pointing straight up in screen Y-down (sx=100, sy=200 -> tx=100, ty=50)
        let (x0, y0) = clip_arrow_tail_to_text_bbox_styled(
            100.0,
            200.0,
            100.0,
            50.0,
            "WWWWWW",
            16.0,
            false,
            false,
            None,
            0.0,
            TextAlign::Center,
            TextVAlign::Center,
            3.5,
            "",
        );
        // Unrotated: exits top edge at y = sy - (0.5 * th + pad)
        assert!((x0 - 100.0).abs() < 1e-6);
        assert!((y0 - (200.0 - (0.5 * th + 3.5))).abs() < 1e-4);

        // Rotated -90 deg (Matplotlib rotation=+90 CCW): exits top edge at y = sy - (0.5 * tw + pad)
        let (x90, y90) = clip_arrow_tail_to_text_bbox_styled(
            100.0,
            200.0,
            100.0,
            50.0,
            "WWWWWW",
            16.0,
            false,
            false,
            None,
            -90.0,
            TextAlign::Center,
            TextVAlign::Center,
            3.5,
            "",
        );
        assert!((x90 - 100.0).abs() < 1e-6);
        assert!(
            (y90 - (200.0 - (0.5 * tw + 3.5))).abs() < 1e-4,
            "expected y90={}, got {y90}",
            200.0 - (0.5 * tw + 3.5)
        );
        assert!(
            y90 < y0 - 20.0,
            "rotated clip should sit well above unrotated clip"
        );

        // Diagonal 45 deg rotated box: ray pointing along rotated text long axis (-45 deg -> up-right)
        let (x45, y45) = clip_arrow_tail_to_text_bbox_styled(
            100.0,
            200.0,
            200.0,
            100.0,
            "WWWWWW",
            16.0,
            false,
            false,
            None,
            -45.0,
            TextAlign::Center,
            TextVAlign::Center,
            3.5,
            "",
        );
        let dist45 = (x45 - 100.0).hypot(y45 - 200.0);
        assert!(
            (dist45 - (0.5 * tw + 3.5)).abs() < 1e-4,
            "expected diagonal exit dist {}, got {dist45}",
            0.5 * tw + 3.5
        );
    }

    #[test]
    fn unit_conversions_match_contract() {
        assert!((inches_to_pt(1.0) - 72.0).abs() < 1e-12);
        assert!((inches_to_pt(2.7) - 194.4).abs() < 1e-12);
        assert!((pt_to_inches(72.0) - 1.0).abs() < 1e-12);
        assert!((em_to_pt(1.0, 8.8) - 8.8).abs() < 1e-12);
        assert!((em_to_pt(0.5, 8.8) - 4.4).abs() < 1e-12);
        assert!((pt_to_px(72.0, 300.0) - 300.0).abs() < 1e-12);
        assert!((pt_to_px(36.0, 144.0) - 72.0).abs() < 1e-12);
    }

    #[test]
    fn text_size_estimation_is_deterministic_and_monotonic() {
        let (w_empty, h_empty) = estimate_text_size("", 10.0, false);
        assert_eq!(w_empty, 0.0);
        assert_eq!(h_empty, 10.0);

        let (w_short, h_short) = estimate_text_size("Time (s)", 9.2, false);
        let (w_long, _) = estimate_text_size("Time (seconds)", 9.2, false);
        let (w_bold, _) = estimate_text_size("Time (s)", 9.2, true);
        assert!(w_short > 0.0);
        assert!(w_long > w_short);
        assert!(w_bold > w_short);

        let (w_multi, h_multi) = estimate_text_size("Line 1\nLonger Line 2", 10.0, false);
        let (w_line2, _) = estimate_text_size("Longer Line 2", 10.0, false);
        assert!((w_multi - w_line2).abs() < 1e-12);
        assert!(h_multi > h_short * 1.5);
    }

    #[test]
    fn text_size_estimation_uses_formatted_mathtext() {
        let raw = r"Signal ($\mu$V) vs Time ($10^{-3}$ s)";
        let formatted = format_mathtext(raw);
        assert_eq!(formatted, "Signal (μV) vs Time (10⁻³ s)");
        assert_eq!(
            estimate_text_size(raw, 9.2, false),
            estimate_text_size(&formatted, 9.2, false)
        );
        let (w_raw_est, _) = estimate_text_size(raw, 9.2, false);
        let (w_unformatted, _) =
            estimate_text_size("Signal (muV) vs Time (10^-3 s) extra", 9.2, false);
        assert!(w_raw_est < w_unformatted);
    }

    #[test]
    fn clip_arrow_tail_exits_padded_text_bbox_along_ray() {
        let (tw, th) = measure_text_size_for_family("Peak Value", 10.0, false, "");
        let pad = 3.0;
        // Horizontal arrow pointing right from centered text at (100, 100) to (200, 100)
        let (cx, cy) = clip_arrow_tail_to_text_bbox(
            100.0,
            100.0,
            200.0,
            100.0,
            "Peak Value",
            10.0,
            TextAlign::Center,
            TextVAlign::Center,
            pad,
        );
        assert!((cx - (100.0 + 0.5 * tw + pad)).abs() < 1e-6);
        assert!((cy - 100.0).abs() < 1e-6);

        // Vertical arrow pointing down from centered text at (100, 100) to (100, 200)
        let (vx, vy) = clip_arrow_tail_to_text_bbox(
            100.0,
            100.0,
            100.0,
            200.0,
            "Peak Value",
            10.0,
            TextAlign::Center,
            TextVAlign::Center,
            pad,
        );
        assert!((vx - 100.0).abs() < 1e-6);
        assert!((vy - (100.0 + 0.5 * th + pad)).abs() < 1e-6);

        // Left-aligned text pointing right exits at sx + tw + pad
        let (lx, ly) = clip_arrow_tail_to_text_bbox(
            50.0,
            50.0,
            200.0,
            50.0,
            "Peak Value",
            10.0,
            TextAlign::Left,
            TextVAlign::Center,
            pad,
        );
        assert!((lx - (50.0 + tw + pad)).abs() < 1e-6);
        assert!((ly - 50.0).abs() < 1e-6);

        // Right-aligned text pointing left exits at sx - tw - pad
        let (rx, ry) = clip_arrow_tail_to_text_bbox(
            200.0,
            50.0,
            10.0,
            50.0,
            "Peak Value",
            10.0,
            TextAlign::Right,
            TextVAlign::Center,
            pad,
        );
        assert!((rx - (200.0 - tw - pad)).abs() < 1e-6);
        assert!((ry - 50.0).abs() < 1e-6);

        // Top-aligned text pointing down exits at sy + th + pad; Bottom-aligned pointing up exits at sy - th - pad
        let (_, ty) = clip_arrow_tail_to_text_bbox(
            100.0,
            50.0,
            100.0,
            200.0,
            "Peak Value",
            10.0,
            TextAlign::Center,
            TextVAlign::Top,
            pad,
        );
        assert!((ty - (50.0 + th + pad)).abs() < 1e-6);

        let (_, by) = clip_arrow_tail_to_text_bbox(
            100.0,
            200.0,
            100.0,
            50.0,
            "Peak Value",
            10.0,
            TextAlign::Center,
            TextVAlign::Bottom,
            pad,
        );
        assert!((by - (200.0 - th - pad)).abs() < 1e-6);

        // Empty text leaves tail unchanged
        assert_eq!(
            clip_arrow_tail_to_text_bbox(
                10.0,
                20.0,
                100.0,
                20.0,
                "",
                10.0,
                TextAlign::Center,
                TextVAlign::Center,
                2.5
            ),
            (10.0, 20.0)
        );
    }

    #[test]
    fn font_family_aware_text_metrics_scales_dejavu_without_changing_default() {
        let base = estimate_text_size_heuristic("Perturbation Response", 10.0, false);
        assert_eq!(
            estimate_text_size_heuristic_for_family(
                "Perturbation Response",
                10.0,
                false,
                "TeX Gyre Heros"
            ),
            base
        );
        assert_eq!(
            estimate_text_size_heuristic_for_family(
                "Perturbation Response",
                10.0,
                false,
                "Helvetica"
            ),
            base
        );
        let dejavu_sans_h = estimate_text_size_heuristic_for_family(
            "Perturbation Response",
            10.0,
            false,
            "DejaVu Sans",
        );
        assert!((dejavu_sans_h.0 - base.0 * 1.10).abs() < 1e-9);
        assert!((dejavu_sans_h.1 - base.1).abs() < 1e-9);

        let dejavu_serif_h = estimate_text_size_heuristic_for_family(
            "Perturbation Response",
            10.0,
            false,
            "DejaVu Serif",
        );
        assert!((dejavu_serif_h.0 - base.0 * 1.08).abs() < 1e-9);

        let dejavu_mono_h = estimate_text_size_heuristic_for_family(
            "Perturbation Response",
            10.0,
            false,
            "DejaVu Sans Mono",
        );
        assert!((dejavu_mono_h.0 - base.0 * 1.08).abs() < 1e-9);

        // Real glyph metrics: "WWWWWWWWWW" >> "iiiiiiiiii" on any proportional sans face,
        // and monospace is wider than proportional sans on narrow strings on all OSes.
        let sans = measure_text_size_for_family("Perturbation Response", 10.0, false, "sans-serif");
        assert!(sans.0 > 50.0);
        let w_wide = measure_text_size_for_family("WWWWWWWWWW", 10.0, false, "sans-serif").0;
        let w_narrow = measure_text_size_for_family("iiiiiiiiii", 10.0, false, "sans-serif").0;
        assert!(
            w_wide > w_narrow * 2.5,
            "got wide={w_wide}, narrow={w_narrow}"
        );
        let w_narrow_mono = measure_text_size_for_family("iiiiiiiiii", 10.0, false, "monospace").0;
        assert!(
            w_narrow_mono > w_narrow * 1.5,
            "got mono={w_narrow_mono}, sans={w_narrow}"
        );

        // When both TeX Gyre Heros and DejaVu Sans are installed on the host, DejaVu Sans
        // measures wider than TeX Gyre Heros.
        let has_heros = std::path::Path::new("/usr/share/fonts/tex-gyre/texgyreheros-regular.otf")
            .exists()
            || std::path::Path::new("/usr/share/fonts/opentype/tex-gyre/texgyreheros-regular.otf")
                .exists();
        let has_dejavu = std::path::Path::new("/usr/share/fonts/TTF/DejaVuSans.ttf").exists()
            || std::path::Path::new("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf").exists();
        if has_heros && has_dejavu {
            let heros = measure_text_size_for_family(
                "Perturbation Response",
                10.0,
                false,
                "TeX Gyre Heros",
            );
            let dejavu =
                measure_text_size_for_family("Perturbation Response", 10.0, false, "DejaVu Sans");
            assert!(
                dejavu.0 > heros.0,
                "got dejavu={}, heros={}",
                dejavu.0,
                heros.0
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn embedded_heros_metrics_match_exact_opentype_advances_without_disk_fonts() {
        let w_resp = font_metrics::measure_embedded_heros_width(
            "Perturbation Response (Hz)",
            10.0,
            false,
            false,
        );
        let w_wide = font_metrics::measure_embedded_heros_width("WWWWWWWWWW", 10.0, false, false);
        let w_narrow = font_metrics::measure_embedded_heros_width("iiiiiiiiii", 10.0, false, false);
        assert!((w_resp - 123.93).abs() < 1e-6, "got {w_resp}");
        assert!((w_wide - 94.40).abs() < 1e-6, "got {w_wide}");
        assert!((w_narrow - 22.20).abs() < 1e-6, "got {w_narrow}");

        // Under CanonicalFontMetricsGuard, measurement must match embedded Heros identically
        // on every OS regardless of installed host fonts.
        {
            let _guard = CanonicalFontMetricsGuard::enter();
            let canon_resp = measure_plain_run_width(
                "Perturbation Response (Hz)",
                10.0,
                false,
                false,
                "TeX Gyre Heros",
            );
            assert!((canon_resp - w_resp).abs() < 1e-9);
        }

        // When TeX Gyre Heros is installed on disk, live ttf-parser advances must also match
        // the embedded table identically.
        let has_heros = std::path::Path::new("/usr/share/fonts/tex-gyre/texgyreheros-regular.otf")
            .exists()
            || std::path::Path::new("/usr/share/fonts/opentype/tex-gyre/texgyreheros-regular.otf")
                .exists();
        if has_heros {
            let live_resp = measure_plain_run_width(
                "Perturbation Response (Hz)",
                10.0,
                false,
                false,
                "TeX Gyre Heros",
            );
            assert!((live_resp - w_resp).abs() < 1e-9);
        }
    }
}
